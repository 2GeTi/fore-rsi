# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-track flat 9-section Markdown knowledge store, `<3ms` validator, and in-memory snapshots.

Every knowledge package (`knowledge/<pkg>/`, `local/knowledge/<pkg>/`, `~/.config/forersi/knowledge/<pkg>/`)
and every per-session `<session>/knowledge/` directory uses one flat, frontmatter-free layout:

    <root>/
    ├── index.md
    └── <category>/
        ├── <slug>.md
        └── <slug>/          # optional companion multi-file source, kernels, test vectors, & probes

Each `<category>/<slug>.md` article begins directly with `# <Propositional Title>` (no YAML
frontmatter), followed by a 1-2 sentence plain-language lead summary paragraph before the first
`## ` heading, and strictly contains all 9 level-2 sections in order (uniformly English or
Simplified Chinese):
    1. `## Motivation` / `## 动机`
    2. `## Applicability` / `## 适用场景`
    3. `## Principles and Analysis` / `## 原理与分析`
    4. `## Method and Implementation` / `## 方法与实现`
    5. `## Experimental Setup` / `## 实验环境与任务设定`
    6. `## Results and Boundaries` / `## 效果与边界`
    7. `## Pitfalls and Troubleshooting` / `## 常见坑与排查`
    8. `## Related Work` / `## 相关工作与知识关联`
    9. `## References` / `## 参考资料`
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from forersi.agent_runtimes.account_profiles.inspection import (
    CLAUDE_CLOUD_FLAGS,
    CLAUDE_GATEWAY_VARS,
    CLAUDE_SECRET_ENV_KEYS,
    HARNESS_DIR_ENV_VAR,
    PI_AMBIENT_KEY_ENV_VARS,
)
from forersi.agent_runtimes.account_profiles.provisioning import HARNESS_AMBIENT_API_KEYS
from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import (
    exclusive_file_lock,
    remove_directory_tree,
    replace_path,
    safe_expanduser,
    write_private_text,
)

__all__ = [
    "DEFAULT_KNOWLEDGE_PROBE_TIMEOUT_SECONDS",
    "HTML_COMMENT_RE",
    "IGNORED_KNOWLEDGE_ASSET_NAMES",
    "INDEX_FILENAME",
    "KNOWLEDGE_DIR_NAME",
    "KNOWLEDGE_PROBE_PYTHON_ENV_VAR",
    "KNOWLEDGE_SECTIONS_EN",
    "KNOWLEDGE_SECTIONS_ZH",
    "LOCAL_OVERLAY_SNAPSHOT_PREFIX",
    "CompanionAsset",
    "KnowledgeEntry",
    "KnowledgeStore",
    "KnowledgeTurnDiff",
    "build_probe_shell_environment",
    "cleanup_knowledge_bytecode_artifacts",
    "compute_knowledge_tree_digest",
    "copy_knowledge_tree",
    "diff_knowledge_snapshots",
    "discover_effective_session_knowledge_roots",
    "discover_persisted_session_knowledge_roots",
    "extract_lead_summary",
    "initialize_empty_knowledge_tree",
    "is_companion_overlay_only_dir",
    "knowledge_template_path",
    "list_knowledge_companion_directories",
    "list_knowledge_companion_files",
    "locate_public_knowledge_anchor",
    "mirror_companion_overlay_tree",
    "mirror_knowledge_tree",
    "parse_knowledge_markdown",
    "prune_shadowed_mounted_knowledge",
    "read_snapshot_package_provenance",
    "read_snapshot_shadowed_cards",
    "rebuild_knowledge_index",
    "resolve_knowledge_probe_python",
    "resolve_knowledge_tree_visibility",
    "resolve_session_knowledge_directory",
    "resolve_sibling_local_overlay_dir",
    "resolve_sibling_local_overlay_path",
    "snapshot_knowledge_files",
    "validate_companion_overlay_tree",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
    "verify_knowledge_turn_precheck",
]

KNOWLEDGE_DIR_NAME = "knowledge"
INDEX_FILENAME = "index.md"
LOCAL_OVERLAY_SNAPSHOT_PREFIX = "@local/"
KNOWLEDGE_PROBE_PYTHON_ENV_VAR = "FORERSI_PROBE_PYTHON"
DEFAULT_KNOWLEDGE_PROBE_TIMEOUT_SECONDS = 15.0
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

_SLUG_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_INDEX_TOP_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$")
_INDEX_CATEGORY_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\.md)\)"
    r"\s*[:：]\s*(.+?)\s*$"
)
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_COMMENT_RE = _HTML_COMMENT_RE
_YAML_FRONTMATTER_RE = re.compile(r"^---[ \t]*\r?\n")
_DISPLAY_MATH_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$[^$\n]+?(?<!\\)\$")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\[\]\n]*\]\(([^()\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
_INLINE_REL_LINK_RE = re.compile(
    r"`((?:\.\./[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*)"
    r"|(?:\./[a-z0-9][a-z0-9-]*/[A-Za-z0-9_./-]+))`"
)
_ANGLE_PLACEHOLDER_LINE_RE = re.compile(r"^\s*<[^>\n]+>\s*$")
_UNFILLED_MARKER_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:"
    r"[\[(<]?(?:TODO|TBD|FIXME)[\])>]?[.:：!]*\s*$"
    r"|(?:TODO|TBD|FIXME)\s*[:：]\s*\S*"
    r")"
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
_MAX_ASSET_FILE_BYTES = 2 * 1024 * 1024
_MAX_ENTRY_ASSETS_BYTES = 16 * 1024 * 1024

type _CompanionAssetOrigin = Literal["public", "local", "session"]
type _KnowledgePackageOrigin = Literal[
    "session",
    "local",
    "project",
    "user",
    "builtin",
    "explicit",
]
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
        """Return the optional companion `<category>/<slug>/` asset directory beside `self.path`."""
        return self.path.with_suffix("")


@dataclass(frozen=True, slots=True)
class KnowledgeTurnDiff:
    """In-memory snapshot comparison produced after a staged `Knowledge` turn settles."""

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
    """Read-only view over `<session>/knowledge/` and mounted `<session>/runtime/knowledge/*` packages.

    Does not create directories on construction so inspecting saved or offline sessions never
    mutates disk. Only `sidecar-knowledge-*` workflows write to knowledge directories.
    """

    def __init__(
        self,
        session_directory: Path,
        *,
        directory: Path | None = None,
        package_roots: Sequence[Path] | None = None,
        on_update: Callable[[], None] | None = None,
    ) -> None:
        """Bind `<session_directory>/knowledge` (or explicit `directory`) and read-only `package_roots`."""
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
        """Return mounted `<package_root>/index.md` paths with at least one unshadowed indexed article."""
        seen_relpaths = {entry.relative_path for entry in self.list_session()}
        active_paths: list[Path] = []
        for root in self.package_roots:
            has_unshadowed = False
            for entry in _read_indexed_entries(root, source="builtin"):
                if entry.relative_path in seen_relpaths:
                    continue
                seen_relpaths.add(entry.relative_path)
                has_unshadowed = True
            if has_unshadowed:
                active_paths.append(root / INDEX_FILENAME)
        return active_paths

    def session_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic `(rel_path, mtime_ns, size)` signature for `<session>/knowledge/`."""
        return _tree_signature(self.directory, prefix="session")

    def combined_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic signature covering `<session>/knowledge/`, mounted packages, and local overlays."""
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
        """Return published session `KnowledgeEntry` items from `<session>/knowledge/index.md`."""
        return _read_indexed_entries(self.directory, source="session")

    def list_packages(self, *, include_shadowed: bool = False) -> list[KnowledgeEntry]:
        """Return mounted package entries deduplicated by logical `<category>/<slug>.md` key.

        When `include_shadowed` is `False` (default), mounted entries whose logical
        `<category>/<slug>.md` key has been superseded by a published card in
        `<session>/knowledge/` (or an earlier mounted package) are automatically shadowed so
        readers resolve session truth first. When `include_shadowed` is `True`, all cross-package
        entries are preserved and deduplicated per `(package_name, relative_path)`.
        """
        shadowed_relpaths = (
            set()
            if include_shadowed
            else {entry.relative_path for entry in self.list_session()}
        )
        seen_keys: set[str | tuple[str, str]] = set()
        entries: list[KnowledgeEntry] = []
        for root in self.package_roots:
            for entry in _read_indexed_entries(root, source="builtin"):
                rel = entry.relative_path
                dedup_key: str | tuple[str, str] = (
                    (entry.package_name or root.name, rel) if include_shadowed else rel
                )
                if rel in shadowed_relpaths or dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                entries.append(entry)
        return entries

    def shadowed_package_map(self) -> dict[str, tuple[str, ...]]:
        """Map session-overridden `<category>/<slug>.md` keys to superseded mounted package names."""
        session_relpaths = {entry.relative_path for entry in self.list_session()}
        if not session_relpaths:
            return {}
        shadowed: dict[str, list[str]] = {}
        for root in self.package_roots:
            manifest_name, _, _ = read_snapshot_package_provenance(root)
            default_pkg = manifest_name or root.name
            for entry in _read_indexed_entries(root, source="builtin"):
                if entry.relative_path not in session_relpaths:
                    continue
                pkg = entry.package_name or default_pkg
                bucket = shadowed.setdefault(entry.relative_path, [])
                if pkg not in bucket:
                    bucket.append(pkg)
            for rel in sorted(read_snapshot_shadowed_cards(root) & session_relpaths):
                bucket = shadowed.setdefault(rel, [])
                if default_pkg not in bucket:
                    bucket.append(default_pkg)
        return {rel: tuple(pkgs) for rel, pkgs in shadowed.items()}

    def list_all(self) -> list[KnowledgeEntry]:
        """Return the single logical view: session entries followed by unshadowed mounted entries."""
        return [*self.list_session(), *self.list_packages(include_shadowed=False)]

    def session_card_highlights(self, *, limit: int = 8) -> list[dict[str, object]]:
        """Return concise metadata for recent published `<session>/knowledge/` cards and probes."""
        session_entries = self.list_session()
        if not session_entries:
            return []
        shadowed_map = self.shadowed_package_map()
        shown = session_entries[-limit:] if limit > 0 else session_entries
        highlights: list[dict[str, object]] = []
        for entry in shown:
            probe_asset = next(
                (asset for asset in entry.companion_assets if asset.path.name == "verify_probe.py"),
                None,
            )
            highlights.append(
                {
                    "relative_path": entry.relative_path,
                    "path": entry.path,
                    "title": entry.title,
                    "summary": entry.summary,
                    "assets_dir": entry.assets_directory if entry.companion_assets else None,
                    "probe_path": probe_asset.path if probe_asset is not None else None,
                    "overrides_packages": shadowed_map.get(entry.relative_path, ()),
                }
            )
        return highlights


# ------------------------------------------------------------------
# Public validation, `<1ms` index generation, and `<0.5ms` snapshots
# ------------------------------------------------------------------


def knowledge_template_path(*, language: Literal["en", "zh"] = "en") -> Path:
    """Return the packaged 9-section Markdown reference template path in `'en'` or `'zh'`."""
    if language not in ("en", "zh"):
        raise ValueError(f"Invalid template language {language!r}; expected 'en' or 'zh'.")
    suffix = "_zh" if language == "zh" else ""
    return _TEMPLATES_DIR / f"article{suffix}.md"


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
            f"{source_label}: YAML frontmatter (`---`) is not allowed; start directly with "
            "`# <Propositional Title>` followed by a 1-2 sentence opening summary paragraph."
        )

    cleaned = _HTML_COMMENT_RE.sub("", without_bom).strip()
    title: str | None = None
    lead_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    active_fence: str | None = None
    fence_open_line = 0

    for line_no, raw_line in enumerate(cleaned.splitlines(), start=1):
        stripped = raw_line.strip()
        fence_match = _FENCE_RE.match(stripped)
        if fence_match is not None:
            marker = fence_match.group(1)
            if active_fence is None:
                if title is not None and not sections:
                    raise ValueError(
                        f"{source_label}:{line_no}: opening summary paragraph before the first "
                        "`## ` section must be plain text without fenced code blocks."
                    )
                active_fence = marker[0] * len(marker)
                fence_open_line = line_no
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            if sections:
                sections[-1][1].append(raw_line)
            continue

        if active_fence is None:
            if raw_line.startswith("# ") and not raw_line.startswith("## "):
                if title is not None:
                    raise ValueError(
                        f"{source_label}:{line_no}: use only one top-level `# <Title>` heading; "
                        "use `## ` and `### ` inside sections."
                    )
                if sections:
                    raise ValueError(
                        f"{source_label}:{line_no}: place `# <Title>` at line 1 before `## ` sections."
                    )
                title = raw_line[2:].strip()
                continue
            if raw_line.startswith("## ") and not raw_line.startswith("### "):
                if title is None:
                    raise ValueError(
                        f"{source_label}:{line_no}: start with `# <Title>` before `## ` sections."
                    )
                sections.append((raw_line[3:].strip(), []))
                continue

        if title is None:
            if stripped:
                raise ValueError(
                    f"{source_label}:{line_no}: start with `# <Title>` before body text."
                )
        elif not sections:
            lead_lines.append(raw_line)
        else:
            sections[-1][1].append(raw_line)

    if active_fence is not None:
        raise ValueError(
            f"{source_label}:{fence_open_line}: unclosed fenced code block `{active_fence}`."
        )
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
        if line.strip() and not line.lstrip().startswith((">", "<!--"))
    ]
    collapsed = " ".join(" ".join(lines).split())
    if len(collapsed) <= _MAX_SUMMARY_CHARS:
        return collapsed
    clipped = collapsed[: _MAX_SUMMARY_CHARS - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{clipped}…"


def _collect_markdown_validation_errors(
    markdown_text: str,
    *,
    source_label: str = "<markdown>",
) -> tuple[str | None, str, list[str]]:
    """Validate structural 9-section invariants and return `(title, lead_summary, errors)`."""
    try:
        title, lead, sections = parse_knowledge_markdown(markdown_text, source_label=source_label)
    except ValueError as err:
        return None, "", [str(err)]

    errors: list[str] = []
    if _has_unfilled_placeholder(title):
        errors.append(f"{source_label}: replace placeholder in `# <Title>` with a real title.")

    lead_summary = extract_lead_summary(lead)
    if not lead_summary or _has_unfilled_placeholder(lead):
        errors.append(
            f"{source_label}: write a non-empty plain-language summary right below `# <Title>` "
            "(before the first `## ` section) stating the core mechanism and applicability."
        )

    actual_headings = tuple(heading for heading, _ in sections)
    if actual_headings not in (KNOWLEDGE_SECTIONS_EN, KNOWLEDGE_SECTIONS_ZH):
        en_expected = " -> ".join(f"`## {h}`" for h in KNOWLEDGE_SECTIONS_EN)
        zh_expected = " -> ".join(f"`## {h}`" for h in KNOWLEDGE_SECTIONS_ZH)
        got = " -> ".join(f"`## {h}`" for h in actual_headings) if actual_headings else "none"
        errors.append(
            f"{source_label}: invalid `## ` section sequence (got {got}). "
            f"Include all 9 sections in exact order: {en_expected} (or Chinese: {zh_expected})."
        )

    for heading, body in sections:
        if not body.strip() or _has_unfilled_placeholder(body):
            errors.append(
                f"{source_label}: section `## {heading}` must contain substantive content."
            )

    if sections and actual_headings in (KNOWLEDGE_SECTIONS_EN, KNOWLEDGE_SECTIONS_ZH):
        ref_heading, ref_body = sections[-1]
        ref_count, ref_errors = _collect_references_section_errors(
            ref_body,
            heading=ref_heading,
            source_label=source_label,
        )
        errors.extend(ref_errors)
        if ref_count > 0:
            errors.extend(
                _collect_inline_citation_bound_errors(
                    markdown_text,
                    ref_heading=ref_heading,
                    ref_count=ref_count,
                    source_label=source_label,
                )
            )

    return " ".join(title.split()), lead_summary, errors


def _format_aggregated_validation_errors(
    errors: Sequence[str],
    *,
    scope_label: str,
) -> str:
    """Format one or more collected structural validation errors into a single clear message."""
    unique_errors = list(dict.fromkeys(e.strip() for e in errors if e and e.strip()))
    if len(unique_errors) == 1:
        return unique_errors[0]
    bullet_lines = "\n".join(f"- {msg}" for msg in unique_errors)
    return f"{len(unique_errors)} validation error(s) in {scope_label}:\n{bullet_lines}"


def validate_knowledge_markdown(
    markdown_text: str,
    *,
    source_label: str = "<markdown>",
) -> tuple[str, str]:
    """Validate `markdown_text` against the 9-section structural contract and return `(title, summary)`.

    Enforces structural invariants in `<0.5ms` (leaving prose readability to positive guidance
    and blind `Checker` review):
        1. Zero YAML frontmatter, single `# <Propositional Title>`, and a non-empty opening summary
           before the first `## ` heading.
        2. Exact 9 ordered `## ` sections (uniformly English or Simplified Chinese), all non-empty
           with no unfilled template stubs outside code blocks or technical context.
        3. Numbered `- [1] ...` Section-9 references and in-range inline `[k]` prose citations.
    """
    title, lead_summary, errors = _collect_markdown_validation_errors(
        markdown_text,
        source_label=source_label,
    )
    if errors or title is None:
        raise ValueError(_format_aggregated_validation_errors(errors, scope_label=source_label))
    return title, lead_summary


def rebuild_knowledge_index(
    root: Path,
    *,
    title: str | None = None,
) -> Path:
    """Scan `<root>/<category>/<slug>.md` in `<1ms` and deterministically write `<root>/index.md`."""
    resolved_root = root.expanduser().resolve()
    resolved_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    index_path = resolved_root / INDEX_FILENAME

    leading_html_comment = ""
    existing_top_title: str | None = None
    existing_category_titles: dict[str, str] = {}
    if index_path.is_file() and not index_path.is_symlink():
        with suppress(OSError, UnicodeError):
            full_existing = index_path.read_text(encoding="utf-8")
            if m_comment := re.match(r"^\ufeff?(<!--.*?-->)[ \t]*\r?\n", full_existing, re.DOTALL):
                leading_html_comment = m_comment.group(1).strip()
            raw_existing = _HTML_COMMENT_RE.sub("", full_existing)
            last_cat_heading: str | None = None
            for raw_line in raw_existing.splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if existing_top_title is None and (m_top := _INDEX_TOP_HEADING_RE.match(raw_line)):
                    if not raw_line.startswith("## "):
                        existing_top_title = m_top.group(1).strip()
                    continue
                if m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
                    if not raw_line.startswith("### "):
                        last_cat_heading = m_cat.group(1).strip()
                    continue
                if (m_bul := _INDEX_BULLET_RE.match(raw_line)) and last_cat_heading:
                    cat_slug = m_bul.group(2).split("/", 1)[0]
                    existing_category_titles.setdefault(cat_slug, last_cat_heading)

    entries_by_cat: dict[str, list[tuple[str, str, str]]] = {}
    all_cjk = False
    errors: list[str] = []
    for cat_dir in sorted(resolved_root.iterdir(), key=lambda p: p.name):
        if (
            not cat_dir.is_dir()
            or cat_dir.is_symlink()
            or cat_dir.name.startswith(".")
            or cat_dir.name in IGNORED_KNOWLEDGE_ASSET_NAMES
        ):
            continue
        if (cat_dir / INDEX_FILENAME).exists():
            errors.append(
                f"Nested `{cat_dir.name}/index.md` is not supported under {resolved_root}; "
                "place `<category>/<slug>.md` directly under the root directory."
            )
            continue
        for md_file in sorted(cat_dir.glob("*.md"), key=lambda p: p.name):
            if md_file.is_symlink() or md_file.name == INDEX_FILENAME:
                continue
            slug = md_file.stem
            try:
                _validate_category_and_slug(cat_dir.name, slug, root=resolved_root)
            except ValueError as err:
                errors.append(str(err))
                continue
            try:
                raw_md = md_file.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as err:
                errors.append(f"{md_file}: unreadable UTF-8 article ({err}).")
                continue
            art_title, art_summary, md_errors = _collect_markdown_validation_errors(
                raw_md,
                source_label=str(md_file),
            )
            if md_errors or art_title is None:
                errors.extend(md_errors)
                continue
            if contains_cjk(art_title) or contains_cjk(art_summary):
                all_cjk = True
            entries_by_cat.setdefault(cat_dir.name, []).append(
                (f"{cat_dir.name}/{slug}.md", art_title, art_summary)
            )
        if cat_dir.name not in entries_by_cat and not errors:
            _remove_empty_category_dir(cat_dir)

    if errors:
        raise ValueError(_format_aggregated_validation_errors(errors, scope_label=str(resolved_root)))

    top_heading = (
        title.strip()
        if title and title.strip()
        else (existing_top_title or ("知识索引" if all_cjk else "Knowledge Index"))
    )
    lines: list[str] = []
    if leading_html_comment:
        lines.extend((leading_html_comment, ""))
    lines.append(f"# {top_heading}")
    for cat_slug in sorted(entries_by_cat):
        cat_heading = existing_category_titles.get(cat_slug) or _humanize_category_slug(cat_slug)
        lines.extend(("", f"## {cat_heading}", ""))
        for rel_posix, art_title, art_summary in entries_by_cat[cat_slug]:
            lines.append(f"- [{art_title}]({rel_posix}): {art_summary}")

    write_private_text(index_path, "\n".join(lines).rstrip() + "\n")
    with suppress(OSError):
        index_path.chmod(0o644)
    return index_path


def locate_public_knowledge_anchor(root: Path) -> tuple[Path, tuple[str, ...]] | None:
    """Return `(enclosing_base, rel_package_parts)` when `root` sits under a public `knowledge/` tree.

    Supports both flat `knowledge/<pkg>` and grouped `knowledge/<group...>/<pkg>` layouts while
    excluding `local/knowledge/`, `runtime/knowledge/`, `outputs/`, `remote_sessions/`, and
    user-global `~/.config/forersi/knowledge/` trees.
    """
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
        if not rel_parts:
            return None
        if any(seg in ("local", "runtime", "outputs", "templates") for seg in rel_parts):
            return None
        base_dir = Path(*prefix_parts) if prefix_parts else Path("/")
        return (base_dir.resolve(), tuple(rel_parts))
    return None


def resolve_knowledge_tree_visibility(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
) -> Literal["public", "private", "session"]:
    """Classify `root` as `'public'` (`knowledge/[<group>/]<pkg>`), `'private'`, or `'session'`."""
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
            if snap_origin in ("project", "builtin"):
                return "public"
            return "session"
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
    """Return `True` when `directory` is a non-symlink companion overlay tree with zero `index.md` packages."""
    with suppress(OSError):
        if (
            directory.is_symlink()
            or not directory.is_dir()
            or directory.parent.name == "templates"
            or (directory / INDEX_FILENAME).exists()
            or (directory / INDEX_FILENAME).is_symlink()
        ):
            return False
        stack: list[Path] = [directory.resolve()]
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


def validate_companion_overlay_tree(
    overlay_root: Path,
    *,
    base_package_root: Path,
) -> dict[str, tuple[Path, ...]]:
    """Validate a zero-fork `local/knowledge/<pkg>/<cat>/<slug>/` companion overlay against `base_package_root`.

    Ensures zero symlinks, zero orphan `<cat>/<slug>/` folders missing a matching `<cat>/<slug>.md`
    article in `base_package_root`, and regular companion files within the 2 MiB / 16 MiB limits.
    """
    candidate_overlay = Path(overlay_root)
    if candidate_overlay.is_symlink():
        raise ValueError(f"Local companion overlay {candidate_overlay} must not be a symlink.")
    resolved_overlay = candidate_overlay.resolve(strict=True)
    if not resolved_overlay.is_dir():
        raise ValueError(f"Local companion overlay {resolved_overlay} is not a directory.")
    if (resolved_overlay / INDEX_FILENAME).exists():
        raise ValueError(
            f"Overlay directory {resolved_overlay} contains `{INDEX_FILENAME}`; either remove "
            f"`{INDEX_FILENAME}` for a companion-only overlay on `{base_package_root}`, or validate "
            "it as a standalone private knowledge package."
        )

    base_entries = validate_knowledge_tree(base_package_root, source="builtin")
    valid_pairs = {(entry.category, entry.slug) for entry in base_entries}
    overlay_files_by_card: dict[str, tuple[Path, ...]] = {}

    for cat_entry in sorted(resolved_overlay.iterdir(), key=lambda p: p.name):
        if cat_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES or cat_entry.name.startswith("."):
            continue
        if cat_entry.is_symlink():
            raise ValueError(
                f"Symlink {cat_entry} is not permitted inside local overlay {resolved_overlay}."
            )
        if not cat_entry.is_dir():
            raise ValueError(
                f"Unexpected file {cat_entry} at root of companion overlay {resolved_overlay}; "
                "place private companion files inside `<category>/<slug>/`."
            )
        for slug_entry in sorted(cat_entry.iterdir(), key=lambda p: p.name):
            if slug_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES or slug_entry.name.startswith("."):
                continue
            if slug_entry.is_symlink():
                raise ValueError(
                    f"Symlink {slug_entry} is not permitted inside local overlay {resolved_overlay}."
                )
            if not slug_entry.is_dir():
                raise ValueError(
                    f"Unexpected file {slug_entry} in companion-only overlay {resolved_overlay}; "
                    f"keep `<category>/<slug>.md` in `{base_package_root}` and place private "
                    "companion files inside `local/knowledge/<pkg>/<category>/<slug>/`."
                )
            pair = (cat_entry.name, slug_entry.name)
            if pair not in valid_pairs:
                raise ValueError(
                    f"Local overlay directory `{cat_entry.name}/{slug_entry.name}/` under "
                    f"{resolved_overlay} does not match any indexed `<category>/<slug>.md` card "
                    f"in `{base_package_root}`."
                )
            validated_files = _validate_entry_assets_directory(slug_entry)
            overlay_files_by_card[f"{cat_entry.name}/{slug_entry.name}"] = tuple(validated_files)

    return overlay_files_by_card


def validate_knowledge_tree(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
    visibility: _KnowledgeTreeVisibility = "auto",
) -> list[KnowledgeEntry]:
    """Deterministically validate a flat 9-section knowledge tree in `<3ms`, aggregating all errors.

    Verifies structural and security invariants (delegating prose style to positive guidance and
    blind `Checker` review):
        - `root` is a non-symlink directory with `<root>/index.md` and zero nested `<subdir>/index.md`
          subtrees.
        - Every indexed `<category>/<slug>.md` passes `validate_knowledge_markdown()` (9 non-empty
          sections, zero YAML frontmatter, valid Section-9 citations) and matches `# <Title>` in `index.md`.
        - 100% of `../<category>/<slug>.md` and `./<slug>/...` relative links across ALL articles
          in the tree resolve to real files on disk inside `root`.
        - Public packages (`knowledge/<pkg>/`) contain zero machine-local paths (`/Users/...`,
          `/home/...`, `C:\\Users\\...`, `/export/...`, `local/knowledge/...`, `cache/repos/...`)
          across articles and public companion files.
        - Zero unindexed files and zero orphan companion `<category>/<slug>/` directories exist.
    """
    candidate_root = Path(root)
    if candidate_root.is_symlink():
        raise ValueError(f"Knowledge root {candidate_root} must not be a symlink.")
    resolved_root = candidate_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"Knowledge root {resolved_root} is not a directory.")

    errors: list[str] = []
    for child_dir in sorted(resolved_root.iterdir(), key=lambda p: p.name):
        if (
            child_dir.is_dir()
            and not child_dir.is_symlink()
            and (child_dir / INDEX_FILENAME).exists()
        ):
            errors.append(
                f"Nested `{child_dir.name}/index.md` found under {resolved_root}; "
                "use flat `<root>/index.md` + `<root>/<category>/<slug>.md`."
            )

    index_path = resolved_root / INDEX_FILENAME
    if index_path.is_symlink() or not index_path.is_file():
        errors.append(f"Missing required knowledge index {index_path}.")
        raise ValueError(_format_aggregated_validation_errors(errors, scope_label=str(resolved_root)))

    manifest_name, manifest_origin, manifest_overlays = (
        read_snapshot_package_provenance(resolved_root)
        if source == "builtin"
        else (None, None, frozenset())
    )
    effective_visibility = (
        resolve_knowledge_tree_visibility(resolved_root, source=source)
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
    raw_index = _HTML_COMMENT_RE.sub("", index_path.read_text(encoding="utf-8").lstrip("\ufeff"))
    top_heading: str | None = None
    current_category_title: str | None = None
    entries: list[KnowledgeEntry] = []
    seen_relpaths: set[str] = set()
    article_texts: list[tuple[Path, str]] = []

    for line_no, raw_line in enumerate(raw_index.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if top_heading is None:
            m_top = _INDEX_TOP_HEADING_RE.match(raw_line)
            if m_top is None or raw_line.startswith("## "):
                errors.append(
                    f"{index_path}:{line_no}: start index.md with a top-level `# <Title>` heading."
                )
                continue
            top_heading = m_top.group(1).strip()
            continue
        if m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
            if raw_line.startswith("### "):
                errors.append(
                    f"{index_path}:{line_no}: use `## <Category>` headings in index.md."
                )
                continue
            current_category_title = m_cat.group(1).strip()
            continue
        m_bul = _INDEX_BULLET_RE.match(raw_line)
        if m_bul is None:
            errors.append(
                f"{index_path}:{line_no}: invalid index line {raw_line!r}; expected "
                "`## <Category>` or `- [Title](<category>/<slug>.md): <summary>`."
            )
            continue
        if not current_category_title:
            errors.append(
                f"{index_path}:{line_no}: place bullet `{raw_line}` under a `## <Category>` heading."
            )
            continue
        indexed_title, rel_posix, raw_summary = m_bul.groups()
        if rel_posix in seen_relpaths:
            errors.append(f"{index_path}:{line_no}: duplicate index entry {rel_posix!r}.")
            continue
        category, filename = rel_posix.split("/", 1)
        slug = filename.removesuffix(".md")
        try:
            _validate_category_and_slug(category, slug, root=resolved_root)
        except ValueError as err:
            errors.append(str(err))
        target_path = resolved_root / category / filename
        if target_path.is_symlink() or not target_path.is_file():
            errors.append(
                f"{index_path}:{line_no}: indexed article `{rel_posix}` does not exist as a regular file."
            )
            continue
        seen_relpaths.add(rel_posix)
        try:
            raw_article = target_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as err:
            errors.append(f"{target_path}: unreadable UTF-8 article ({err}).")
            continue
        article_texts.append((target_path, raw_article))
        actual_title, extracted_summary, md_errors = _collect_markdown_validation_errors(
            raw_article,
            source_label=str(target_path),
        )
        errors.extend(md_errors)
        norm_indexed = " ".join(indexed_title.split())
        if actual_title is not None and norm_indexed != actual_title:
            errors.append(
                f"{index_path}:{line_no}: indexed title {norm_indexed!r} does not match "
                f"`# {actual_title}` in {target_path}."
            )
        clean_summary = " ".join(raw_summary.split()) or extracted_summary
        if not clean_summary:
            errors.append(f"{index_path}:{line_no}: summary for `{rel_posix}` must not be empty.")
        resolved_article_path = target_path.resolve(strict=True)
        card_prefix = f"{category}/{slug}/"
        card_overlay_rels = frozenset(
            ov[len(card_prefix) :] for ov in manifest_overlays if ov.startswith(card_prefix)
        )
        entries.append(
            KnowledgeEntry(
                category=category,
                category_title=current_category_title,
                slug=slug,
                title=actual_title or norm_indexed,
                summary=clean_summary,
                path=resolved_article_path,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=_collect_companion_assets(
                    article_path=resolved_article_path,
                    source=source,
                    package_origin=pkg_origin,
                    overlay_assets_directory=None,
                    local_overlay_relpaths=card_overlay_rels,
                ),
            )
        )

    if top_heading is None and not errors:
        errors.append(f"{index_path} is empty; include a top-level `# <Title>` heading.")

    valid_asset_dirs: set[Path] = set()
    public_companion_files: list[Path] = []
    for entry in entries:
        assets_dir = entry.assets_directory
        try:
            validated_assets = _validate_entry_assets_directory(assets_dir)
        except ValueError as err:
            errors.append(str(err))
            if assets_dir.is_dir() and not assets_dir.is_symlink():
                valid_asset_dirs.add(assets_dir.resolve(strict=True))
            continue
        if assets_dir.is_dir():
            valid_asset_dirs.add(assets_dir.resolve(strict=True))
            if effective_visibility == "public":
                public_companion_files.extend(
                    asset_file
                    for asset_file in validated_assets
                    if asset_file.relative_to(resolved_root).as_posix() not in manifest_overlays
                )

    valid_category_dirs = {
        (resolved_root / entry.category).resolve(strict=True)
        for entry in entries
        if (resolved_root / entry.category).is_dir()
    }
    for path in _iter_tree_paths(resolved_root):
        rel_parts = path.relative_to(resolved_root).parts
        if _is_ignored_asset_parts(rel_parts):
            continue
        if path.is_symlink():
            errors.append(f"Symlink {path} is not permitted inside {resolved_root}.")
            continue
        resolved_candidate = path.resolve(strict=True)
        if any(
            resolved_candidate == asset_root or resolved_candidate.is_relative_to(asset_root)
            for asset_root in valid_asset_dirs
        ):
            continue
        if resolved_candidate == index_path.resolve(strict=True):
            continue
        if path.is_dir():
            if resolved_candidate not in valid_category_dirs:
                errors.append(
                    f"Orphan directory {path} under {resolved_root}; companion directories must "
                    "match an indexed `<category>/<slug>.md` article."
                )
            continue
        rel_posix = path.relative_to(resolved_root).as_posix()
        if rel_posix not in seen_relpaths:
            errors.append(
                f"Unindexed file {path} under {resolved_root}; rebuild `{INDEX_FILENAME}` or place "
                "companion files inside `<category>/<slug>/`."
            )

    shadowed_cards = (
        read_snapshot_shadowed_cards(resolved_root) if source == "builtin" else frozenset()
    )
    for article_path, raw_article in article_texts:
        errors.extend(
            _collect_article_relative_link_errors(
                article_path,
                raw_article,
                resolved_root=resolved_root,
                shadowed_cards=shadowed_cards,
            )
        )
        if effective_visibility == "public":
            errors.extend(_collect_public_local_path_leak_errors(article_path, raw_article))

    if effective_visibility == "public":
        for asset_path in public_companion_files:
            errors.extend(_collect_public_companion_file_leak_errors(asset_path))

    if errors:
        raise ValueError(_format_aggregated_validation_errors(errors, scope_label=str(resolved_root)))

    return entries


def _normalize_executable_path(path: Path) -> Path:
    """Canonicalize parent directory while preserving the final executable symlink name (PEP 405)."""
    expanded = Path(os.path.abspath(safe_expanduser(path) or path))
    with suppress(OSError):
        return expanded.parent.resolve() / expanded.name
    return expanded


_PYTHON_EXE_NAME_RE = re.compile(
    r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$",
    re.IGNORECASE,
)


def _is_python_executable_file(path: Path) -> bool:
    """Return `True` strictly for concrete executable Python interpreter binaries."""
    with suppress(OSError):
        if not path.is_file():
            return False
        if not _PYTHON_EXE_NAME_RE.fullmatch(path.name):
            return False
        return os.name == "nt" or os.access(path, os.X_OK)
    return False


def _probe_python_from_shebang(script_path: Path) -> str | None:
    """Extract an explicit concrete Python interpreter from line-1 `#!` of `script_path`."""
    with suppress(OSError, UnicodeError):
        with script_path.open("rb") as fh:
            first_line = fh.readline(512).decode("utf-8", errors="ignore").strip()
        if not first_line.startswith("#!"):
            return None
        body = first_line[2:].strip()
        if not body:
            return None
        direct = safe_expanduser(body.strip("\"'"))
        if (
            direct is not None
            and direct.name.lower() != "env"
            and direct.is_absolute()
            and _is_python_executable_file(direct)
        ):
            return str(_normalize_executable_path(direct))
        try:
            parts = shlex.split(body, posix=(os.name != "nt"))
        except ValueError:
            parts = body.split()
        if not parts:
            return None
        head = safe_expanduser(parts[0].strip("\"'"))
        if (
            head is not None
            and head.name.lower() != "env"
            and head.is_absolute()
            and _is_python_executable_file(head)
        ):
            return str(_normalize_executable_path(head))
    return None


def _venv_python_executable(env_root: Path) -> Path | None:
    """Return the executable Python binary inside a virtual or conda environment root, if present."""
    expanded = safe_expanduser(env_root)
    if expanded is None:
        return None
    candidates = (
        (
            expanded / "Scripts" / "python.exe",
            expanded / "python.exe",
            expanded / "bin" / "python3",
            expanded / "bin" / "python",
        )
        if os.name == "nt"
        else (
            expanded / "bin" / "python3",
            expanded / "bin" / "python",
            expanded / "Scripts" / "python.exe",
        )
    )
    for cand in candidates:
        if _is_python_executable_file(cand):
            return _normalize_executable_path(cand)
    return None


def _resolve_python_spec(raw_spec: str, *, search_path: str | None = None) -> str | None:
    """Resolve an explicit Python path or command name without dereferencing PEP 405 venv symlinks."""
    cleaned = raw_spec.strip()
    if not cleaned:
        return None
    if os.sep in cleaned or (os.altsep and os.altsep in cleaned) or cleaned.startswith("~"):
        cand = safe_expanduser(cleaned)
        if cand is not None and _is_python_executable_file(cand):
            return str(_normalize_executable_path(cand))
        return None
    found = shutil.which(cleaned, path=search_path)
    if found and _is_python_executable_file(Path(found)):
        return str(_normalize_executable_path(Path(found)))
    return None


def resolve_knowledge_probe_python(
    *,
    probe_python: str | Path | None = None,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
) -> str:
    """Resolve the Python interpreter for `<category>/<slug>/verify_probe.py` execution.

    Priority order strictly prefers task-scoped environments over ambient host shell settings and
    ForeRSI's own isolated tool venv so probes inherit the task's domain libraries (`scipy`,
    `qiskit`, `torch`, etc.):
        1. Explicit `probe_python` argument.
        2. `FORERSI_PROBE_PYTHON` in `task_env` then `os.environ`.
        3. Task-scoped `VIRTUAL_ENV` / `CONDA_PREFIX` in `task_env`.
        4. Project-local `<working_directory>/.venv` or `<working_directory>/venv`.
        5. `python3` / `python` found on `task_env["PATH"]` (when explicitly provided).
        6. Ambient host `VIRTUAL_ENV` / `CONDA_PREFIX` in `os.environ`.
        7. When `sys.executable` lives inside an isolated tool venv (`uv/tools/` or `pipx/venvs/`),
           prefer `python3` / `python` on `os.environ["PATH"]` before falling back to `sys.executable`.
    """
    env_map = task_env or {}
    task_path = (env_map.get("PATH") or "").strip() or None
    process_path = os.environ.get("PATH") or None
    merged_path = (
        f"{task_path}{os.pathsep}{process_path}"
        if (task_path and process_path)
        else (task_path or process_path)
    )

    if probe_python is not None and (
        resolved := _resolve_python_spec(str(probe_python), search_path=merged_path)
    ):
        return resolved

    for raw_override in (
        env_map.get(KNOWLEDGE_PROBE_PYTHON_ENV_VAR, ""),
        os.environ.get(KNOWLEDGE_PROBE_PYTHON_ENV_VAR, ""),
    ):
        if raw_override and (
            resolved := _resolve_python_spec(raw_override, search_path=merged_path)
        ):
            return resolved

    for env_dir_str in (
        env_map.get("VIRTUAL_ENV", ""),
        env_map.get("CONDA_PREFIX", ""),
    ):
        if (clean_env_dir := env_dir_str.strip()) and (
            venv_py := _venv_python_executable(Path(clean_env_dir))
        ):
            return str(venv_py)

    if working_directory is not None:
        resolved_wd = working_directory.expanduser().resolve()
        for venv_name in (".venv", "venv"):
            if venv_py := _venv_python_executable(resolved_wd / venv_name):
                return str(venv_py)

    py_names = ("python", "python3") if os.name == "nt" else ("python3", "python")
    if task_path:
        for py_name in py_names:
            if resolved := _resolve_python_spec(py_name, search_path=task_path):
                return resolved

    for env_dir_str in (
        os.environ.get("VIRTUAL_ENV", ""),
        os.environ.get("CONDA_PREFIX", ""),
    ):
        if (clean_env_dir := env_dir_str.strip()) and (
            venv_py := _venv_python_executable(Path(clean_env_dir))
        ):
            return str(venv_py)

    sys_exe_posix = _normalize_executable_path(Path(sys.executable)).as_posix().lower()
    if any(
        marker in sys_exe_posix
        for marker in ("/uv/tools/", "/pipx/venvs/", "/.local/share/uv/tools/")
    ):
        for py_name in py_names:
            if (
                resolved := _resolve_python_spec(py_name, search_path=process_path)
            ) and Path(resolved).as_posix().lower() != sys_exe_posix:
                return resolved

    return sys.executable


def compute_knowledge_tree_digest(
    files: Mapping[str, bytes],
    *,
    changed_rel_paths: Sequence[str] | None = None,
    probe_python: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint across knowledge files and optional probe context."""
    digest = hashlib.sha256()
    for rel_posix, payload in sorted(files.items()):
        digest.update(rel_posix.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(payload).digest())
        digest.update(b"\n")
    if changed_rel_paths is not None:
        digest.update(b"__changed__\0")
        for rel in sorted({r.strip() for r in changed_rel_paths if r and r.strip()}):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\n")
    if probe_python:
        digest.update(b"__python__\0")
        digest.update(probe_python.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


_PROTECTED_HARNESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "HOME",
        "USERPROFILE",
        "CODEX_SQLITE_HOME",
        "MCP_TOOL_TIMEOUT",
        "AGY_ADC_AUTH",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_MODEL",
        "OPENAI_BASE_URL",
        "GEMINI_API_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        *HARNESS_DIR_ENV_VAR.values(),
        *CLAUDE_SECRET_ENV_KEYS,
        *CLAUDE_GATEWAY_VARS,
        *CLAUDE_CLOUD_FLAGS,
        *PI_AMBIENT_KEY_ENV_VARS,
        *(key for keys in HARNESS_AMBIENT_API_KEYS.values() for key in keys),
    }
)
_PROTECTED_HARNESS_ENV_PREFIXES: tuple[str, ...] = (
    "FORERSI_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_",
    "CODEX_",
    "CLAUDE_",
    "PI_",
    "AGY_",
    "ANTIGRAVITY_",
    "HERDR_",
    "XDG_",
)
_PROTECTED_HARNESS_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY",
    "_API_KEYS",
    "_AUTH_TOKEN",
    "_OAUTH_TOKEN",
    "_BASE_URL",
)


def _is_protected_harness_env_key(key: str) -> bool:
    upper = key.strip().upper()
    if upper == KNOWLEDGE_PROBE_PYTHON_ENV_VAR:
        return False
    return (
        upper in _PROTECTED_HARNESS_ENV_KEYS
        or upper.startswith(_PROTECTED_HARNESS_ENV_PREFIXES)
        or upper.endswith(_PROTECTED_HARNESS_ENV_SUFFIXES)
    )


def _merge_delimited_env_entries(
    *raw_values: str | Path | None,
) -> str:
    """Merge `os.pathsep`-delimited environment paths preserving order and deduplicating entries."""
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        for token in text.split(os.pathsep):
            cleaned = token.strip()
            if not cleaned:
                continue
            norm = os.path.normcase(cleaned)
            if norm not in seen:
                seen.add(norm)
                ordered.append(cleaned)
    return os.pathsep.join(ordered)


def build_probe_shell_environment(
    *,
    probe_python: str | Path | None = None,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
    extra_python_paths: Sequence[str | Path] = (),
    base_env: Mapping[str, str] | None = None,
    include_base_env: bool = False,
) -> dict[str, str | None]:
    """Build single-source task probe env overrides for agent shells and `verify_probe.py` subprocesses.

    Propagates `FORERSI_PROBE_PYTHON`, venv/conda `PATH` + `VIRTUAL_ENV`/`CONDA_PREFIX` (with
    `PYTHONHOME` cleared), `PYTHONPATH`, `LD_LIBRARY_PATH`, `PYTHONDONTWRITEBYTECODE=1`, and
    non-harness task environment variables while protecting CLI harness auth/profile isolation keys.
    """
    host_env = dict(os.environ if base_env is None else base_env)
    env_lookup_ci = {k.upper(): k for k in host_env} if os.name == "nt" else {}
    effective_python = resolve_knowledge_probe_python(
        probe_python=probe_python,
        task_env=task_env,
        working_directory=working_directory,
    )
    py_path = _normalize_executable_path(Path(effective_python))
    bin_dir = py_path.parent
    env_root = bin_dir.parent
    is_venv = bin_dir.name.lower() in ("bin", "scripts") and (env_root / "pyvenv.cfg").is_file()
    is_conda = (
        bin_dir.name.lower() in ("bin", "scripts") and (env_root / "conda-meta").is_dir()
    ) or (bin_dir / "conda-meta").is_dir()
    conda_root = env_root if (env_root / "conda-meta").is_dir() else bin_dir

    path_key = env_lookup_ci.get("PATH", "PATH") if os.name == "nt" else "PATH"
    py_path_key = env_lookup_ci.get("PYTHONPATH", "PYTHONPATH") if os.name == "nt" else "PYTHONPATH"
    ld_key = "LD_LIBRARY_PATH"
    host_path = host_env.get(path_key, "")
    host_pythonpath = host_env.get(py_path_key, "")
    host_ld_path = host_env.get(ld_key, "")

    overrides: dict[str, str | None] = {
        KNOWLEDGE_PROBE_PYTHON_ENV_VAR: effective_python,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHOME": None,
    }
    task_path_raw = ""
    task_pythonpaths: list[str] = []
    task_ld_paths: list[str] = []

    if task_env:
        for raw_key, raw_val in task_env.items():
            clean_key = raw_key.strip()
            if not clean_key or _is_protected_harness_env_key(clean_key):
                continue
            key_upper = clean_key.upper()
            if key_upper == "PYTHONPATH":
                if raw_val.strip():
                    task_pythonpaths.append(raw_val.strip())
                continue
            if key_upper == "LD_LIBRARY_PATH":
                if raw_val.strip():
                    task_ld_paths.append(raw_val.strip())
                continue
            if key_upper == "PATH":
                expanded = raw_val.replace("$PATH", host_path).replace("${PATH}", host_path)
                if os.name == "nt":
                    expanded = re.sub(r"%PATH%", host_path, expanded, flags=re.IGNORECASE)
                task_path_raw = expanded
                continue
            if key_upper in (
                "VIRTUAL_ENV",
                "CONDA_PREFIX",
                "PYTHONHOME",
                KNOWLEDGE_PROBE_PYTHON_ENV_VAR,
            ):
                continue
            target_key = env_lookup_ci.get(key_upper, clean_key) if os.name == "nt" else clean_key
            overrides[target_key] = raw_val

    if is_venv:
        overrides["VIRTUAL_ENV"] = str(env_root)
        overrides["CONDA_PREFIX"] = None
    elif is_conda:
        overrides["CONDA_PREFIX"] = str(conda_root)
        overrides["VIRTUAL_ENV"] = None
    elif str(py_path) != str(_normalize_executable_path(Path(sys.executable))):
        overrides["VIRTUAL_ENV"] = None
        overrides["CONDA_PREFIX"] = None

    if is_venv or is_conda or task_path_raw:
        merged_path = _merge_delimited_env_entries(
            str(bin_dir) if (is_venv or is_conda) else None,
            task_path_raw or None,
            host_path or None,
        )
        if merged_path:
            overrides[path_key] = merged_path

    merged_pythonpath = _merge_delimited_env_entries(
        *(str(p) for p in extra_python_paths),
        *task_pythonpaths,
        host_pythonpath or None,
    )
    if merged_pythonpath:
        overrides[py_path_key] = merged_pythonpath

    if task_ld_paths:
        merged_ld = _merge_delimited_env_entries(*task_ld_paths, host_ld_path or None)
        if merged_ld:
            overrides[ld_key] = merged_ld

    if not include_base_env:
        return overrides

    combined: dict[str, str | None] = dict(host_env)
    for key, val in overrides.items():
        if val is None:
            combined.pop(key, None)
        else:
            combined[key] = val
    return combined


def verify_knowledge_turn_precheck(
    root: Path,
    *,
    overlay_root: Path | None = None,
    source: Literal["session", "builtin"] = "builtin",
    visibility: _KnowledgeTreeVisibility = "auto",
    changed_rel_paths: Sequence[str] | None = None,
    probe_timeout_seconds: float = DEFAULT_KNOWLEDGE_PROBE_TIMEOUT_SECONDS,
    probe_python: str | Path | None = None,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
) -> tuple[list[KnowledgeEntry], tuple[str, ...]]:
    """Run deterministic structural and `<15s` probe prechecks before committing a `Knowledge` turn.

    Called symmetrically across `sidecar-knowledge-{live,distill,survey}` inside
    `KnowledgeAgent.submit_knowledge_turn` and (when content digest changes) inside
    `CheckerAgent.verify_knowledge_turn`. Automatically cleans `__pycache__` / `.pyc` / `.pyo`
    artifacts before and after execution and aggregates all structural and probe failures in one
    pass instead of stopping on the first error.
    """
    resolved_root = root.expanduser().resolve()
    resolved_overlay = (
        Path(os.path.abspath(overlay_root.expanduser())) if overlay_root is not None else None
    )

    def _clean_bytecode() -> None:
        cleanup_knowledge_bytecode_artifacts(resolved_root)
        if resolved_overlay is not None and resolved_overlay.is_dir():
            cleanup_knowledge_bytecode_artifacts(resolved_overlay)

    _clean_bytecode()
    try:
        rebuild_knowledge_index(resolved_root)
        entries = validate_knowledge_tree(
            resolved_root,
            source=source,
            visibility=visibility,
        )
        if resolved_overlay is not None and (
            resolved_overlay.exists() or resolved_overlay.is_symlink()
        ):
            validate_companion_overlay_tree(
                resolved_overlay,
                base_package_root=resolved_root,
            )

        entries_by_rel = {entry.relative_path: entry for entry in entries}
        target_entries = _select_touched_entries(entries_by_rel, changed_rel_paths)
        bounded_timeout = max(1.0, float(probe_timeout_seconds))
        resolved_python = resolve_knowledge_probe_python(
            probe_python=probe_python,
            task_env=task_env,
            working_directory=working_directory,
        )
        executed_probes: list[str] = []
        probe_errors: list[str] = []
        for entry in target_entries:
            entry_probes, entry_errors = _verify_entry_companion_probes(
                entry,
                resolved_root=resolved_root,
                overlay_root=resolved_overlay,
                timeout_seconds=bounded_timeout,
                probe_python=resolved_python,
                task_env=task_env,
                working_directory=working_directory,
            )
            for probe_rel in entry_probes:
                if probe_rel not in executed_probes:
                    executed_probes.append(probe_rel)
            probe_errors.extend(entry_errors)
        if probe_errors:
            raise ValueError(
                _format_aggregated_validation_errors(probe_errors, scope_label=str(resolved_root))
            )
        return entries, tuple(executed_probes)
    finally:
        _clean_bytecode()


def snapshot_knowledge_files(
    root: Path,
    *,
    overlay_root: Path | None = None,
) -> dict[str, bytes]:
    """Read `{rel_posix: raw_bytes}` across `root` (and optional `@local/` `overlay_root`) in `<0.5ms`."""
    resolved = root.expanduser().resolve()
    snapshot: dict[str, bytes] = {}
    if resolved.is_dir() and not resolved.is_symlink():
        for candidate in _iter_tree_paths(resolved):
            rel_parts = candidate.relative_to(resolved).parts
            if (
                _is_ignored_asset_parts(rel_parts)
                or candidate.is_symlink()
                or not candidate.is_file()
            ):
                continue
            snapshot[candidate.relative_to(resolved).as_posix()] = candidate.read_bytes()
    if overlay_root is not None:
        ov_candidate = Path(os.path.abspath(overlay_root.expanduser()))
        if ov_candidate.is_dir() and not ov_candidate.is_symlink():
            resolved_ov = ov_candidate.resolve()
            for candidate in _iter_tree_paths(resolved_ov):
                rel_parts = candidate.relative_to(resolved_ov).parts
                if (
                    _is_ignored_asset_parts(rel_parts)
                    or candidate.is_symlink()
                    or not candidate.is_file()
                ):
                    continue
                rel_key = candidate.relative_to(resolved_ov).as_posix()
                snapshot[f"{LOCAL_OVERLAY_SNAPSHOT_PREFIX}{rel_key}"] = candidate.read_bytes()
    return snapshot


def diff_knowledge_snapshots(
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
) -> KnowledgeTurnDiff:
    """Compute card counts, added/modified/removed paths, and `difflib` unified diff across snapshots."""

    def is_card_rel(rel_posix: str) -> bool:
        parts = rel_posix.split("/")
        return len(parts) == 2 and parts[1].endswith(".md") and parts[1] != INDEX_FILENAME

    cards_before = sum(1 for k in before_files if is_card_rel(k))
    cards_after = sum(1 for k in after_files if is_card_rel(k))
    added = tuple(sorted(k for k in after_files if k not in before_files and k != INDEX_FILENAME))
    removed = tuple(sorted(k for k in before_files if k not in after_files and k != INDEX_FILENAME))
    modified = tuple(
        sorted(
            k
            for k in after_files
            if k in before_files and k != INDEX_FILENAME and after_files[k] != before_files[k]
        )
    )

    diff_chunks: list[str] = []
    added_lines = 0
    removed_lines = 0
    all_keys = sorted((set(before_files) | set(after_files)) - {INDEX_FILENAME})
    for rel_key in all_keys:
        old_bytes = before_files.get(rel_key)
        new_bytes = after_files.get(rel_key)
        if old_bytes == new_bytes:
            continue
        try:
            old_lines = old_bytes.decode("utf-8").splitlines() if old_bytes is not None else []
            new_lines = new_bytes.decode("utf-8").splitlines() if new_bytes is not None else []
        except UnicodeDecodeError:
            old_len = len(old_bytes) if old_bytes is not None else 0
            new_len = len(new_bytes) if new_bytes is not None else 0
            diff_chunks.append(f"Binary file {rel_key} changed ({old_len} -> {new_len} bytes)")
            continue
        from_label = f"a/{rel_key}" if old_bytes is not None else "/dev/null"
        to_label = f"b/{rel_key}" if new_bytes is not None else "/dev/null"
        hunk_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=from_label,
                tofile=to_label,
                lineterm="",
            )
        )
        for line in hunk_lines:
            if line.startswith("+") and not line.startswith("+++"):
                added_lines += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed_lines += 1
        if hunk_lines:
            diff_chunks.append("\n".join(hunk_lines))

    return KnowledgeTurnDiff(
        added=added,
        modified=modified,
        removed=removed,
        cards_before=cards_before,
        cards_after=cards_after,
        added_lines=added_lines,
        removed_lines=removed_lines,
        unified_diff="\n\n".join(diff_chunks),
    )


def initialize_empty_knowledge_tree(
    destination_dir: Path,
    *,
    title: str = "Knowledge Index",
) -> Path:
    """Create a schema-valid empty flat knowledge directory with `<destination_dir>/index.md`."""
    resolved = destination_dir.expanduser().resolve()
    resolved.mkdir(mode=0o755, parents=True, exist_ok=True)
    index_file = resolved / INDEX_FILENAME
    if not index_file.is_file():
        write_private_text(index_file, f"# {title.strip() or 'Knowledge Index'}\n")
        with suppress(OSError):
            index_file.chmod(0o644)
    validate_knowledge_tree(resolved, source="builtin")
    return resolved


def copy_knowledge_tree(source_dir: Path, destination_dir: Path) -> Path:
    """Copy a flat knowledge tree cleanly into `destination_dir`, omitting cache noise."""
    src = source_dir.expanduser().resolve()
    dst = destination_dir.expanduser().resolve()
    if not src.is_dir():
        raise ValueError(f"Source knowledge directory does not exist: {src}")
    if src == dst:
        return dst
    if dst.exists():
        remove_directory_tree(dst)
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)

    def ignore_names(_directory: str, names: list[str]) -> set[str]:
        return {
            n for n in names if n in IGNORED_KNOWLEDGE_ASSET_NAMES or n.endswith((".pyc", ".pyo"))
        }

    shutil.copytree(src, dst, symlinks=False, ignore=ignore_names)
    index_file = dst / INDEX_FILENAME
    if not index_file.is_file():
        rebuild_knowledge_index(dst)
    return dst


def cleanup_knowledge_bytecode_artifacts(root: Path) -> int:
    """Remove Python `__pycache__` directories and `.pyc`/`.pyo` files under `root` without following symlinks."""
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
    root: Path,
    *,
    category: str | None = None,
) -> tuple[Path, ...]:
    """Return existing non-empty `<category>/<slug>/` companion code/probe directories under `root`."""
    clean_category = (category or "").strip().strip("/")
    entries = _read_indexed_entries(root, source="builtin")
    companion_dirs: list[Path] = []
    for entry in entries:
        if clean_category and entry.category != clean_category:
            continue
        if entry.companion_assets:
            companion_dirs.append(entry.assets_directory)
    return tuple(companion_dirs)


def list_knowledge_companion_files(
    root: Path,
    *,
    category: str | None = None,
) -> tuple[Path, ...]:
    """Return `<category>/<slug>/*` companion scripts/probes interleaved across categories under `root`.

    Prioritizes runnable `.py` mechanism scripts across all cards and categories first, followed by
    runnable `*probe*.py` falsification scripts, then other companion code files, and finally
    `.md` coordinate maps (`code_refs.md`) so earlier cards' `code_refs.md` files never crowd
    subsequent cards' `.py` scripts out of bounded Turn-1 or prompt windows.
    """
    clean_category = (category or "").strip().strip("/")
    entries = _read_indexed_entries(root, source="builtin")
    tiers_by_category: tuple[dict[str, list[Path]], ...] = ({}, {}, {}, {})
    for entry in entries:
        if clean_category and entry.category != clean_category:
            continue
        if not entry.companion_assets:
            continue
        ordered_assets = sorted(
            (asset.path for asset in entry.companion_assets),
            key=lambda p: p.name,
        )
        for path in ordered_assets:
            suffix_low = path.suffix.lower()
            if suffix_low == ".py":
                tier_idx = 1 if "probe" in path.stem.lower() else 0
            elif suffix_low == ".md":
                tier_idx = 3
            else:
                tier_idx = 2
            tiers_by_category[tier_idx].setdefault(entry.category, []).append(path)

    interleaved: list[Path] = []
    for by_category in tiers_by_category:
        buckets = [items for _, items in sorted(by_category.items())]
        idx = 0
        while True:
            added_in_round = False
            for bucket in buckets:
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
                    added_in_round = True
            if not added_in_round:
                break
            idx += 1
    return tuple(interleaved)


def mirror_knowledge_tree(
    source_dir: Path,
    target_dir: Path,
    *,
    visibility: _KnowledgeTreeVisibility = "auto",
) -> Path:
    """Validate `source_dir` and atomically swap it into `target_dir`."""
    src = source_dir.expanduser().resolve()
    dst = target_dir.expanduser().resolve()
    effective_visibility = (
        resolve_knowledge_tree_visibility(dst) if visibility == "auto" else visibility
    )
    validate_knowledge_tree(src, source="builtin", visibility=effective_visibility)
    if src == dst:
        return dst

    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    nonce = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    staging = dst.parent / f".{dst.name}.staging-{nonce}"
    backup = dst.parent / f".{dst.name}.backup-{nonce}"
    if staging.exists():
        remove_directory_tree(staging)
    if backup.exists():
        remove_directory_tree(backup)

    copy_knowledge_tree(src, staging)
    validate_knowledge_tree(staging, source="builtin", visibility=effective_visibility)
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


def mirror_companion_overlay_tree(
    source_overlay: Path | None,
    target_overlay: Path,
    *,
    base_package_root: Path,
) -> Path | None:
    """Atomically publish or prune a validated private `local/knowledge/<pkg>/` companion overlay."""
    dst = Path(os.path.abspath(target_overlay.expanduser()))
    stop_root: Path | None = None
    for parent in dst.parents:
        if parent.name == KNOWLEDGE_DIR_NAME and parent.parent.name == "local":
            stop_root = parent.parent
            break

    has_source_files = False
    if source_overlay is not None and source_overlay.is_dir() and not source_overlay.is_symlink():
        cleanup_knowledge_bytecode_artifacts(source_overlay)
        has_source_files = any(
            p.is_file()
            and not p.is_symlink()
            and not _is_ignored_asset_parts(p.relative_to(source_overlay).parts)
            for p in _iter_tree_paths(source_overlay)
        )

    if not has_source_files or source_overlay is None:
        if dst.is_symlink():
            dst.unlink(missing_ok=True)
        elif dst.is_dir():
            remove_directory_tree(dst)
        elif dst.is_file():
            dst.unlink(missing_ok=True)
        if stop_root is not None:
            cur = dst.parent
            while cur != stop_root and cur.is_relative_to(stop_root):
                with suppress(OSError):
                    if not cur.is_symlink() and cur.is_dir() and not any(cur.iterdir()):
                        cur.rmdir()
                        cur = cur.parent
                        continue
                break
        return None

    src = source_overlay.expanduser().resolve()
    validate_companion_overlay_tree(src, base_package_root=base_package_root)
    if src == dst:
        return dst

    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    nonce = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    staging = dst.parent / f".{dst.name}.staging-{nonce}"
    backup = dst.parent / f".{dst.name}.backup-{nonce}"
    if staging.exists():
        remove_directory_tree(staging)
    if backup.exists():
        remove_directory_tree(backup)

    def ignore_names(_directory: str, names: list[str]) -> set[str]:
        return {
            n for n in names if n in IGNORED_KNOWLEDGE_ASSET_NAMES or n.endswith((".pyc", ".pyo"))
        }

    shutil.copytree(src, staging, symlinks=False, ignore=ignore_names)
    validate_companion_overlay_tree(staging, base_package_root=base_package_root)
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


def _remove_empty_category_dir(cat_dir: Path) -> None:
    """Remove `cat_dir` when it contains nothing except ignored non-symlink artifacts (e.g. `.DS_Store`)."""
    if cat_dir.is_symlink() or not cat_dir.is_dir():
        return
    with suppress(OSError):
        children = list(cat_dir.iterdir())
        if any(
            child.is_symlink()
            or not (
                child.name in IGNORED_KNOWLEDGE_ASSET_NAMES
                or child.name.endswith((".pyc", ".pyo"))
            )
            for child in children
        ):
            return
        for child in children:
            if child.is_dir() and not child.is_symlink():
                remove_directory_tree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        cat_dir.rmdir()


def _format_package_summary(entries: Sequence[KnowledgeEntry]) -> tuple[int, str]:
    """Build `(entry_count, description)` summary matching `resolver._inspect_validated_knowledge_leaf`."""
    count = len(entries)
    cats: list[str] = []
    for entry in entries:
        if entry.category_title not in cats:
            cats.append(entry.category_title)
    cat_preview = ", ".join(cats[:4])
    if len(cats) > 4:
        cat_preview = f"{cat_preview}, +{len(cats) - 4} more"
    noun = "article" if count == 1 else "articles"
    desc = f"{count} {noun} ({cat_preview})" if cat_preview else f"{count} {noun}"
    return count, desc


def prune_shadowed_mounted_knowledge(session_directory: Path) -> dict[str, tuple[str, ...]]:
    """Physically prune mounted `<session>/runtime/knowledge/<pkg>/` copies overridden by `<session>/knowledge/`.

    Single physical owner ensuring published session override cards supersede mounted copies on
    disk as well as in memory:
        lock `<session>/runtime/knowledge/.manifest.lock`
          --> read published `<category>/<slug>.md` keys from `<session>/knowledge/index.md`
          --> per package: persist `shadowed_cards` tombstones into `manifest.json` FIRST
          --> remove matching `<pkg>/<cat>/<slug>.md`, companion `<pkg>/<cat>/<slug>/`, and empty `<pkg>/<cat>/`
          --> atomically rebuild `<pkg>/index.md` & refresh `entry_count`, `description`, and `local_overlay_files`
    """
    session_root = session_directory.expanduser().resolve()
    runtime_kb_root = session_root / "runtime" / KNOWLEDGE_DIR_NAME
    if runtime_kb_root.is_symlink() or not runtime_kb_root.is_dir():
        return {}

    pruned_by_rel: dict[str, list[str]] = {}
    lock_path = runtime_kb_root / ".manifest.lock"
    with exclusive_file_lock(lock_path):
        session_entries = KnowledgeStore(session_root, package_roots=()).list_session()
        session_relpaths = {entry.relative_path for entry in session_entries}
        if not session_relpaths:
            return {}

        manifest_file = runtime_kb_root / "manifest.json"
        manifest_payload: dict[str, object] = {}
        manifest_entries: list[dict[str, object]] = []
        if manifest_file.is_file() and not manifest_file.is_symlink():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed = json.loads(manifest_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    manifest_payload = dict(parsed)
                    raw_list = parsed.get("knowledge")
                    if isinstance(raw_list, list):
                        manifest_entries = [
                            dict(item) for item in raw_list if isinstance(item, dict)
                        ]
        by_slug: dict[str, dict[str, object]] = {
            slug: item
            for item in manifest_entries
            if (slug := str(item.get("slug") or "").strip())
        }

        def _persist_manifest() -> None:
            manifest_payload["knowledge"] = manifest_entries
            write_private_text(
                manifest_file,
                json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
            )
            with suppress(OSError):
                manifest_file.chmod(0o644)

        pkg_dirs: list[Path] = []
        seen_pkg_dirs: set[Path] = set()
        for item in manifest_entries:
            slug = str(item.get("slug") or "").strip()
            if not slug or "/" in slug or "\\" in slug:
                continue
            cand = (runtime_kb_root / slug).resolve()
            if (
                cand not in seen_pkg_dirs
                and cand.is_dir()
                and not cand.is_symlink()
                and (cand / INDEX_FILENAME).is_file()
            ):
                seen_pkg_dirs.add(cand)
                pkg_dirs.append(cand)
        with suppress(OSError):
            for child in sorted(runtime_kb_root.iterdir(), key=lambda p: p.name):
                if (
                    child.is_dir()
                    and not child.is_symlink()
                    and not child.name.startswith(".")
                    and (child / INDEX_FILENAME).is_file()
                ):
                    resolved_child = child.resolve()
                    if resolved_child not in seen_pkg_dirs:
                        seen_pkg_dirs.add(resolved_child)
                        pkg_dirs.append(resolved_child)

        for pkg_dir in pkg_dirs:
            slug = pkg_dir.name
            entry_meta = by_slug.get(slug)
            pkg_name = (
                str(entry_meta.get("name") or "").strip() if entry_meta is not None else ""
            ) or slug
            prior_entries = _read_indexed_entries(pkg_dir, source="builtin")
            matched_rels: set[str] = {
                entry.relative_path
                for entry in prior_entries
                if entry.relative_path in session_relpaths
            }
            index_file = pkg_dir / INDEX_FILENAME
            if index_file.is_file() and not index_file.is_symlink():
                with suppress(OSError, UnicodeError):
                    raw_index = _HTML_COMMENT_RE.sub(
                        "", index_file.read_text(encoding="utf-8").lstrip("\ufeff")
                    )
                    for raw_line in raw_index.splitlines():
                        if m_bul := _INDEX_BULLET_RE.match(raw_line):
                            rel_posix = m_bul.group(2)
                            if rel_posix in session_relpaths:
                                matched_rels.add(rel_posix)
            for rel in session_relpaths:
                cat, filename = rel.split("/", 1)
                card_slug = filename.removesuffix(".md")
                md_cand = pkg_dir / cat / filename
                assets_cand = pkg_dir / cat / card_slug
                if (
                    md_cand.exists()
                    or md_cand.is_symlink()
                    or assets_cand.exists()
                    or assets_cand.is_symlink()
                ):
                    matched_rels.add(rel)

            if not matched_rels:
                continue

            if entry_meta is None:
                prior_count, prior_desc = _format_package_summary(prior_entries)
                new_meta: dict[str, object] = {
                    "slug": slug,
                    "name": pkg_name,
                    "description": prior_desc,
                    "entry_count": prior_count,
                    "origin": "explicit",
                    "source_directory": "",
                }
                entry_meta = new_meta
                manifest_entries.append(entry_meta)
                by_slug[slug] = entry_meta

            # Tombstone-first: persist `shadowed_cards` BEFORE deleting any card or companion files
            # so concurrent validators and crash recovery never observe unexempted missing links.
            raw_shadowed = entry_meta.get("shadowed_cards")
            existing_shadowed = {
                str(rel).strip()
                for rel in (raw_shadowed if isinstance(raw_shadowed, list) else ())
                if isinstance(rel, str) and str(rel).strip()
            }
            updated_shadowed = sorted(existing_shadowed | matched_rels)
            if updated_shadowed != (
                sorted(existing_shadowed) if isinstance(raw_shadowed, list) else []
            ) or not manifest_file.is_file():
                entry_meta["shadowed_cards"] = updated_shadowed
                _persist_manifest()
            else:
                entry_meta["shadowed_cards"] = updated_shadowed

            for rel in sorted(matched_rels):
                cat, filename = rel.split("/", 1)
                card_slug = filename.removesuffix(".md")
                md_path = pkg_dir / cat / filename
                assets_dir = pkg_dir / cat / card_slug
                with suppress(OSError):
                    md_path.unlink(missing_ok=True)
                if assets_dir.is_symlink():
                    with suppress(OSError):
                        assets_dir.unlink(missing_ok=True)
                elif assets_dir.is_dir():
                    remove_directory_tree(assets_dir, ignore_errors=True)
                elif assets_dir.is_file():
                    with suppress(OSError):
                        assets_dir.unlink(missing_ok=True)
                _remove_empty_category_dir(pkg_dir / cat)
                bucket = pruned_by_rel.setdefault(rel, [])
                if pkg_name not in bucket:
                    bucket.append(pkg_name)

            rebuild_knowledge_index(pkg_dir)
            remaining = _read_indexed_entries(pkg_dir, source="builtin")
            rem_count, rem_desc = _format_package_summary(remaining)
            entry_meta["entry_count"] = rem_count
            entry_meta["description"] = rem_desc

            raw_overlays = entry_meta.get("local_overlay_files")
            if isinstance(raw_overlays, list):
                pruned_prefixes = tuple(f"{rel.removesuffix('.md')}/" for rel in matched_rels)
                kept_overlays = [
                    str(ov).strip().strip("/")
                    for ov in raw_overlays
                    if isinstance(ov, str)
                    and str(ov).strip()
                    and not str(ov).strip().strip("/").startswith(pruned_prefixes)
                ]
                if kept_overlays:
                    entry_meta["local_overlay_files"] = kept_overlays
                else:
                    entry_meta.pop("local_overlay_files", None)
            _persist_manifest()

    return {rel: tuple(pkgs) for rel, pkgs in pruned_by_rel.items()}


def discover_persisted_session_knowledge_roots(session_directory: Path) -> tuple[Path, ...]:
    """Return snapshotted `<session>/runtime/knowledge/<slug>/` package roots on disk."""
    runtime_kb_root = session_directory.expanduser().resolve() / "runtime" / KNOWLEDGE_DIR_NAME
    if not runtime_kb_root.is_dir():
        return ()
    manifest_file = runtime_kb_root / "manifest.json"
    ordered: list[Path] = []
    seen: set[Path] = set()
    if manifest_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(manifest_file.read_text(encoding="utf-8"))
            raw_list = payload.get("knowledge") if isinstance(payload, dict) else None
            if isinstance(raw_list, list):
                for item in raw_list:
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
    if isinstance(ckpt, Mapping):
        raw_out = ckpt.get("output_target_dir")
        if isinstance(raw_out, str) and raw_out.strip():
            cand = safe_expanduser(raw_out.strip())
            if cand is not None:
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
# Private craft, relative-link, index-reading, and signature helpers
# ------------------------------------------------------------------


def _validate_category_and_slug(category: str, slug: str, *, root: Path) -> None:
    if slug == "index" or slug.endswith("_zh"):
        raise ValueError(
            f"Reserved entry filename `{category}/{slug}.md` under {root}; write a topic slug."
        )
    if not _SLUG_SEGMENT_RE.match(category) or not _SLUG_SEGMENT_RE.match(slug):
        raise ValueError(
            "Use lowercase kebab-case ASCII directory and file names (`<category>/<slug>.md`, "
            f"letters/digits/hyphens only); got `{category}/{slug}.md` under {root}."
        )


_HIDDEN_LINK_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:(?:\s|$)")
_NUMBERED_REF_BULLET_RE = re.compile(r"^-\s+\[(\d+)\]\s+(\S.*)$")
_CLICKABLE_HTTP_LINK_RE = re.compile(r"\[[^\]\n]+\]\(\s*https?://[^)\s]+\s*\)")
_RAW_HTTP_URL_RE = re.compile(r"https?://\S+")
_BARE_ARXIV_RE = re.compile(r"\barXiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_EPHEMERAL_CACHE_REF_RE = re.compile(r"(?:^|[\s`(/])cache/(?:repos|literature)(?:/|[\s`.,;)]|$)")
_MARKDOWN_LINK_SPAN_RE = re.compile(r"!?\[[^\[\]\n]*\]\([^()\n]*\)")
_INLINE_CITATION_GROUP_RE = re.compile(r"(?<![!A-Za-z0-9_`])\[(\d+(?:\s*,\s*\d+)*)\](?!\s*[\(:])")
_TECHNICAL_INDEX_PREFIX_RE = re.compile(
    r"(?:"
    r"[=:∈→⇒×]"
    r"|->|=>"
    r"|\b(?:in|of|at|on|qubit|qubits|wire|wires|axis|axes|dim|dims|shape|shapes|"
    r"index|indices|idx|slot|slots|rank|ranks|node|nodes|state|states|basis|"
    r"register|registers|tensor|tensors|array|arrays|vector|vectors|matrix|matrices|"
    r"list|lists|tuple|tuples|interval|intervals|range|ranges|slice|slices|batch|"
    r"size|sizes|level|levels|pair|pairs|subset|subsets|group|groups|set|sets|"
    r"channel|channels|mode|modes|layer|layers|head|heads|block|blocks|tile|tiles|"
    r"bucket|buckets|bin|bins|step|steps|stage|stages|core|cores|gpu|gpus|gate|gates)\b"
    r"|(?:下标|索引|形状|维度|区间|比特|量子比特|数组|张量|向量|矩阵|列表|集合|通道)"
    r")\s*$",
    re.IGNORECASE,
)


def _collect_references_section_errors(
    body: str,
    *,
    heading: str,
    source_label: str,
) -> tuple[int, list[str]]:
    """Verify `## References` / `## 参考资料` uses `- [1] ...` items and clickable `https://` links."""
    without_comments = _HTML_COMMENT_RE.sub("", body)
    active_fence: str | None = None
    numbered_indices: list[int] = []
    errors: list[str] = []
    for raw_line in without_comments.splitlines():
        stripped = raw_line.strip()
        fence_match = _FENCE_RE.match(stripped)
        if fence_match is not None:
            marker = fence_match.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            continue
        if active_fence is not None or not stripped:
            continue

        if _HIDDEN_LINK_DEF_RE.match(raw_line):
            errors.append(
                f"{source_label}: section `## {heading}` uses `[n]: ...` link-reference definition "
                f"syntax (`{stripped[:90]}`), which CommonMark hides from rendered output; "
                "write explicit hyphenated bullets `- [1] ...` instead."
            )
            continue

        if m_ref := _NUMBERED_REF_BULLET_RE.match(stripped):
            numbered_indices.append(int(m_ref.group(1)))
        elif stripped.startswith(("- ", "* ")) and not raw_line.startswith(("  ", "\t")):
            errors.append(
                f"{source_label}: section `## {heading}` bullet `{stripped[:90]}` must start with "
                "an explicit numbered citation prefix `- [1] ...`, `- [2] ...`."
            )

        without_clickable_links = _CLICKABLE_HTTP_LINK_RE.sub(" ", raw_line)
        if m_bare := _RAW_HTTP_URL_RE.search(without_clickable_links):
            errors.append(
                f"{source_label}: section `## {heading}` contains a non-clickable URL "
                f"`{m_bare.group(0)[:80]}`; format external URLs as clickable Markdown links "
                "`[label](https://...)`."
            )
        if m_arxiv := _BARE_ARXIV_RE.search(without_clickable_links):
            errors.append(
                f"{source_label}: section `## {heading}` leaves bare unlinked `{m_arxiv.group(0)}`; "
                "format as `[arXiv:...](https://arxiv.org/abs/...)`."
            )
        if _EPHEMERAL_CACHE_REF_RE.search(without_clickable_links):
            errors.append(
                f"{source_label}: section `## {heading}` cites an ephemeral local `cache/` path "
                f"(`{stripped[:95]}`); cite permanent upstream URLs/commits or session node artifacts."
            )

    if not numbered_indices:
        errors.append(
            f"{source_label}: section `## {heading}` must list numbered `- [1] ...` reference items."
        )
    else:
        expected_indices = list(range(1, len(numbered_indices) + 1))
        if numbered_indices != expected_indices:
            errors.append(
                f"{source_label}: section `## {heading}` reference numbers must run sequentially "
                f"`1..{len(numbered_indices)}` (`- [1] ...`, `- [2] ...`); got `{numbered_indices}`."
            )
    return len(numbered_indices), errors


def _collect_inline_citation_bound_errors(
    markdown_text: str,
    *,
    ref_heading: str,
    ref_count: int,
    source_label: str,
) -> list[str]:
    """Verify body prose cites Section 9 cleanly without false-firing on array/tensor/qubit indices.

    Multi-element integer lists such as `[1, 2]`, `[1, 5, 7, 11]`, `[2, 4, 8]`, or `[16, 32]` and
    0-based or technically-prefixed brackets (`qubit [5]`, `shape [2]`, `= [1]`) are never rejected
    as out-of-bounds citations; only genuine standalone prose `[k]` references outside `1..ref_count`
    are flagged.
    """
    body_before_refs = markdown_text.rsplit(f"## {ref_heading}", 1)[0]
    without_comments = _HTML_COMMENT_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        body_before_refs.lstrip("\ufeff"),
    )
    without_display_math = _DISPLAY_MATH_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        without_comments,
    )
    valid_inline_citations = 0
    errors: list[str] = []
    active_fence: str | None = None
    for line_no, raw_line in enumerate(without_display_math.splitlines(), start=1):
        stripped = raw_line.strip()
        fence_match = _FENCE_RE.match(stripped)
        if fence_match is not None:
            marker = fence_match.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            continue
        if active_fence is not None or not stripped:
            continue
        is_table_row = stripped.startswith("|") and stripped.endswith("|")
        unmasked = _MARKDOWN_LINK_SPAN_RE.sub(
            " ",
            _INLINE_CODE_RE.sub(" ", _INLINE_MATH_RE.sub(" ", raw_line)),
        )
        for m_cite in _INLINE_CITATION_GROUP_RE.finditer(unmasked):
            raw_tokens = [tok.strip() for tok in m_cite.group(1).split(",") if tok.strip()]
            if not raw_tokens or not all(tok.isdigit() for tok in raw_tokens):
                continue
            nums = [int(tok) for tok in raw_tokens]
            prefix = unmasked[max(0, m_cite.start() - 32) : m_cite.start()]
            if _TECHNICAL_INDEX_PREFIX_RE.search(prefix):
                continue
            # Comma-separated numeric brackets (`[1, 2]`, `[1, 5, 7, 11]`, `[2, 4, 8]`) are
            # ubiquitous array, tensor, interval, and qubit-index literals in technical prose;
            # count them if every entry lies in `1..ref_count`, never false-reject out-of-range lists.
            if len(nums) >= 2:
                if all(1 <= idx <= ref_count for idx in nums):
                    valid_inline_citations += len(nums)
                continue
            idx = nums[0]
            if idx == 0:
                continue
            if 1 <= idx <= ref_count:
                valid_inline_citations += 1
            elif not is_table_row:
                errors.append(
                    f"{source_label}:{line_no}: inline citation `[{m_cite.group(1)}]` references "
                    f"`[{idx}]`, outside Section 9 range `1..{ref_count}` (`{stripped[:95]}`)."
                )
    if ref_count > 0 and valid_inline_citations == 0:
        errors.append(
            f"{source_label}: body prose before `## {ref_heading}` must contain at least one "
            f"inline `[k]` citation referencing Section 9 (`1..{ref_count}`)."
        )
    return errors


def _select_touched_entries(
    entries_by_rel: Mapping[str, KnowledgeEntry],
    changed_rel_paths: Sequence[str] | None,
) -> list[KnowledgeEntry]:
    """Select newly added or modified entries (including companion and `@local/` overlay edits)."""
    if changed_rel_paths is None:
        return [entries_by_rel[key] for key in sorted(entries_by_rel)]
    selected: set[str] = set()
    for raw_rel in changed_rel_paths:
        clean = raw_rel.strip().removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX).lstrip("./")
        if not clean or clean == INDEX_FILENAME:
            continue
        if clean in entries_by_rel:
            selected.add(clean)
            continue
        parts = clean.split("/")
        if len(parts) >= 3:
            owner_card = f"{parts[0]}/{parts[1]}.md"
            if owner_card in entries_by_rel:
                selected.add(owner_card)
    return [entries_by_rel[key] for key in sorted(selected)]


def _collect_regular_python_files(assets_dir: Path | None) -> tuple[Path, ...]:
    """Return regular non-symlink `.py` files under `assets_dir`, or `()` when absent."""
    if assets_dir is None or assets_dir.is_symlink() or not assets_dir.is_dir():
        return ()
    resolved_dir = assets_dir.resolve(strict=True)
    py_files: list[Path] = []
    for candidate in _iter_tree_paths(resolved_dir):
        rel_parts = candidate.relative_to(resolved_dir).parts
        if _is_ignored_asset_parts(rel_parts) or candidate.is_symlink() or not candidate.is_file():
            continue
        if candidate.suffix == ".py":
            py_files.append(candidate)
    return tuple(py_files)


def _verify_entry_companion_probes(
    entry: KnowledgeEntry,
    *,
    resolved_root: Path,
    overlay_root: Path | None = None,
    timeout_seconds: float,
    probe_python: str,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
) -> tuple[tuple[str, ...], list[str]]:
    """Syntax-check companion `.py` files and run explicit zero-arg `verify_probe.py` under `probe_python -B`."""
    base_assets_dir = (
        entry.assets_directory.resolve(strict=True)
        if not entry.assets_directory.is_symlink() and entry.assets_directory.is_dir()
        else None
    )
    resolved_ov_root = (
        overlay_root.resolve(strict=True)
        if overlay_root is not None and not overlay_root.is_symlink() and overlay_root.is_dir()
        else None
    )
    ov_cand = (
        resolved_ov_root / entry.category / entry.slug if resolved_ov_root is not None else None
    )
    overlay_assets_dir = (
        ov_cand.resolve(strict=True)
        if ov_cand is not None and not ov_cand.is_symlink() and ov_cand.is_dir()
        else None
    )

    scoped_py_files: list[tuple[Path, Path, str]] = [
        *[
            (
                py_file,
                base_assets_dir,
                py_file.relative_to(resolved_root).as_posix(),
            )
            for py_file in _collect_regular_python_files(base_assets_dir)
            if base_assets_dir is not None
        ],
        *[
            (
                py_file,
                overlay_assets_dir,
                f"{LOCAL_OVERLAY_SNAPSHOT_PREFIX}{py_file.relative_to(resolved_ov_root).as_posix()}",
            )
            for py_file in _collect_regular_python_files(overlay_assets_dir)
            if overlay_assets_dir is not None and resolved_ov_root is not None
        ],
    ]
    if not scoped_py_files:
        return (), []

    probe_targets: list[tuple[Path, Path, str]] = []
    errors: list[str] = []
    for py_file, owning_assets_dir, rel_label in scoped_py_files:
        try:
            source_text = py_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as err:
            errors.append(f"{py_file}: unreadable Python file ({err}).")
            continue
        try:
            ast.parse(source_text, filename=str(py_file))
        except SyntaxError as error:
            errors.append(f"{py_file}:{error.lineno}: Python syntax error: {error.msg}")
            continue
        if py_file.name == "verify_probe.py":
            probe_targets.append((py_file, owning_assets_dir, rel_label))

    if not probe_targets:
        return (), errors

    companion_py_dirs = [d for d in (overlay_assets_dir, base_assets_dir) if d is not None]
    executed: list[str] = []
    for target_py, owning_assets_dir, rel_label in probe_targets:
        effective_python = _probe_python_from_shebang(target_py) or probe_python
        raw_probe_env = build_probe_shell_environment(
            probe_python=effective_python,
            task_env=task_env,
            working_directory=working_directory,
            extra_python_paths=companion_py_dirs,
            include_base_env=True,
        )
        probe_env = {k: v for k, v in raw_probe_env.items() if v is not None}
        try:
            completed = subprocess.run(
                [effective_python, "-B", str(target_py)],
                cwd=str(owning_assets_dir),
                env=probe_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            errors.append(
                f"Companion probe `{rel_label}` exceeded `{timeout_seconds:.1f}s` budget "
                f"(python: `{effective_python}`)."
            )
            continue
        except OSError as error:
            errors.append(
                f"Companion probe `{rel_label}` could not launch `{effective_python}`: {error}"
            )
            continue
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()[-400:]
            errors.append(
                f"Companion probe `{rel_label}` exited with code `{completed.returncode}` "
                f"(python: `{effective_python}`): {tail or 'no output'}"
            )
            continue
        executed.append(rel_label)

    return tuple(executed), errors


def _collect_article_relative_link_errors(
    article_path: Path,
    markdown_text: str,
    *,
    resolved_root: Path,
    shadowed_cards: frozenset[str] = frozenset(),
) -> list[str]:
    """Return errors for any broken or escaping `../<category>/<slug>.md` or `./<slug>/...` link."""
    without_comments = _HTML_COMMENT_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        markdown_text.lstrip("\ufeff"),
    )
    active_fence: str | None = None
    article_dir = article_path.parent.resolve(strict=True)
    shadowed_categories = {card.split("/", 1)[0] for card in shadowed_cards if "/" in card}
    errors: list[str] = []

    for line_no, raw_line in enumerate(without_comments.splitlines(), start=1):
        stripped = raw_line.strip()
        fence_match = _FENCE_RE.match(stripped)
        if fence_match is not None:
            marker = fence_match.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            continue
        if active_fence is not None or not stripped:
            continue

        targets: list[str] = []
        line_without_code = _INLINE_CODE_RE.sub(" ", raw_line)
        for m_link in _MARKDOWN_LINK_RE.finditer(line_without_code):
            targets.append(m_link.group(1).strip())
        for m_inline in _INLINE_REL_LINK_RE.finditer(raw_line):
            targets.append(m_inline.group(1).strip())

        for raw_target in targets:
            if not raw_target or raw_target.startswith(
                ("http://", "https://", "mailto:", "#", "file://")
            ):
                continue
            path_part = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
            if not path_part or "<" in path_part or ">" in path_part or "{" in path_part:
                continue
            resolved_target = (article_dir / path_part).resolve(strict=False)
            if not resolved_target.is_relative_to(resolved_root):
                errors.append(
                    f"{article_path}:{line_no}: relative link `{raw_target}` escapes knowledge root "
                    f"`{resolved_root}`."
                )
                continue
            if path_part.endswith("/"):
                exists = resolved_target.is_dir() and not resolved_target.is_symlink()
            else:
                exists = resolved_target.is_file() and not resolved_target.is_symlink()
            if not exists:
                rel_missing = resolved_target.relative_to(resolved_root).as_posix()
                if shadowed_cards:
                    rel_parts = rel_missing.split("/")
                    if (
                        path_part.endswith("/")
                        and len(rel_parts) == 1
                        and rel_parts[0] in shadowed_categories
                    ):
                        continue
                    owner_card = (
                        rel_missing
                        if len(rel_parts) == 2 and rel_parts[1].endswith(".md")
                        else (f"{rel_parts[0]}/{rel_parts[1]}.md" if len(rel_parts) >= 2 else "")
                    )
                    if owner_card and owner_card in shadowed_cards:
                        continue
                errors.append(
                    f"{article_path}:{line_no}: broken relative knowledge link `{raw_target}` "
                    f"(missing `{rel_missing}`)."
                )
    return errors


def _validate_entry_assets_directory(assets_directory: Path) -> list[Path]:
    """Validate optional `<category>/<slug>/` companion files."""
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
        rel_parts = candidate.relative_to(resolved_assets).parts
        if _is_ignored_asset_parts(rel_parts):
            continue
        if candidate.is_symlink():
            raise ValueError(
                f"Symlink {candidate} is not permitted inside companion assets {resolved_assets}."
            )
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise ValueError(f"Companion asset {candidate} must be a regular file.")
        size = candidate.stat().st_size
        if size > _MAX_ASSET_FILE_BYTES:
            raise ValueError(
                f"Companion asset {candidate} ({size:,} bytes) exceeds 2 MiB per-file limit."
            )
        total_bytes += size
        if total_bytes > _MAX_ENTRY_ASSETS_BYTES:
            raise ValueError(
                f"Companion assets under {resolved_assets} ({total_bytes:,} bytes) exceed 16 MiB limit."
            )
        files.append(candidate)
    if not files:
        raise ValueError(
            f"Empty companion directory {resolved_assets}; remove it or add companion files."
        )
    return files


def _collect_public_local_path_leak_errors(file_path: Path, text: str) -> list[str]:
    """Return errors for machine-local absolute paths and private tier paths inside public `knowledge/<pkg>/`."""
    errors: list[str] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if match := _PUBLIC_LOCAL_PATH_LEAK_RE.search(raw_line):
            leaked = match.group(0)
            errors.append(
                f"{file_path}:{line_no}: public knowledge package contains machine-local or private "
                f"path `{leaked}`; use pinned public `https://...` commit links / repository-relative "
                "paths, or place local private files under Git-ignored "
                "`local/knowledge/<pkg>/<category>/<slug>/`."
            )
    return errors


def _collect_public_companion_file_leak_errors(asset_path: Path) -> list[str]:
    """Scan UTF-8 text companion files in public `knowledge/<pkg>/` for machine-local path leaks."""
    try:
        raw_bytes = asset_path.read_bytes()
    except OSError:
        return []
    if b"\x00" in raw_bytes[:8192]:
        return []
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return []
    return _collect_public_local_path_leak_errors(asset_path, decoded)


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
        entries = payload.get("knowledge") if isinstance(payload, dict) else None
        if isinstance(entries, list):
            for item in entries:
                if not isinstance(item, dict):
                    continue
                if str(item.get("slug") or "").strip() != resolved_root.name:
                    continue
                raw_name = str(item.get("name") or "").strip() or None
                raw_origin = str(item.get("origin") or "").strip()
                origin: _KnowledgePackageOrigin | None = (
                    raw_origin  # type: ignore[assignment]
                    if raw_origin in ("local", "project", "user", "builtin", "explicit")
                    else None
                )
                raw_overlays = item.get("local_overlay_files")
                overlays = (
                    frozenset(
                        str(rel).strip().strip("/")
                        for rel in raw_overlays
                        if isinstance(rel, str) and str(rel).strip()
                    )
                    if isinstance(raw_overlays, list)
                    else frozenset()
                )
                return (raw_name, origin, overlays)
    return (None, None, frozenset())


def read_snapshot_shadowed_cards(package_root: Path) -> frozenset[str]:
    """Read `<category>/<slug>.md` cards pruned from `package_root` via `manifest.json`."""
    resolved_root = Path(package_root).expanduser().resolve()
    manifest_file = resolved_root.parent / "manifest.json"
    if not manifest_file.is_file() or manifest_file.is_symlink():
        return frozenset()
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        entries = payload.get("knowledge") if isinstance(payload, dict) else None
        if isinstance(entries, list):
            for item in entries:
                if not isinstance(item, dict):
                    continue
                if str(item.get("slug") or "").strip() != resolved_root.name:
                    continue
                raw_shadowed = item.get("shadowed_cards")
                if isinstance(raw_shadowed, list):
                    return frozenset(
                        str(rel).strip().strip("/")
                        for rel in raw_shadowed
                        if isinstance(rel, str) and str(rel).strip()
                    )
                return frozenset()
    return frozenset()


_COMPANION_LINE_COUNT_LOCK = threading.Lock()
_COMPANION_LINE_COUNT_CACHE: OrderedDict[tuple[Path, int, int], int | None] = OrderedDict()


def _stat_companion_asset(
    candidate: Path,
    *,
    relative_path: str,
    containment_root: Path,
    origin: _CompanionAssetOrigin,
) -> CompanionAsset:
    """Stat `candidate` and sample UTF-8 line count off-thread with bounded `(path, mtime, size)` LRU."""
    try:
        st = candidate.stat()
        mtime_ns, size_bytes = st.st_mtime_ns, st.st_size
    except OSError:
        return CompanionAsset(
            relative_path=relative_path,
            path=candidate,
            containment_root=containment_root,
            origin=origin,
        )

    cache_key = (candidate, mtime_ns, size_bytes)
    with _COMPANION_LINE_COUNT_LOCK:
        if cache_key in _COMPANION_LINE_COUNT_CACHE:
            _COMPANION_LINE_COUNT_CACHE.move_to_end(cache_key)
            return CompanionAsset(
                relative_path=relative_path,
                path=candidate,
                containment_root=containment_root,
                origin=origin,
                mtime_ns=mtime_ns,
                size_bytes=size_bytes,
                line_count=_COMPANION_LINE_COUNT_CACHE[cache_key],
            )

    if size_bytes == 0:
        line_count: int | None = 0
    else:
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
        relative_path=relative_path,
        path=candidate,
        containment_root=containment_root,
        origin=origin,
        mtime_ns=mtime_ns,
        size_bytes=size_bytes,
        line_count=line_count,
    )


def _collect_companion_assets(
    *,
    article_path: Path,
    source: Literal["session", "builtin"],
    package_origin: _KnowledgePackageOrigin,
    overlay_assets_directory: Path | None,
    local_overlay_relpaths: frozenset[str],
) -> tuple[CompanionAsset, ...]:
    """Scan `<category>/<slug>/` and any `local/knowledge/` overlay off-thread into immutable `CompanionAsset`s."""
    by_rel: dict[str, CompanionAsset] = {}
    base_root = article_path.parent.parent.resolve()
    default_origin: _CompanionAssetOrigin = (
        "session"
        if (source == "session" or package_origin == "session")
        else ("local" if package_origin in ("local", "user") else "public")
    )
    assets_dir = article_path.with_suffix("")
    with suppress(OSError):
        if not assets_dir.is_symlink() and assets_dir.is_dir():
            resolved_assets = assets_dir.resolve(strict=True)
            for candidate in _iter_tree_paths(resolved_assets):
                rel_parts = candidate.relative_to(resolved_assets).parts
                if (
                    _is_ignored_asset_parts(rel_parts)
                    or candidate.is_symlink()
                    or not candidate.is_file()
                ):
                    continue
                rel_posix = candidate.relative_to(resolved_assets).as_posix()
                origin: _CompanionAssetOrigin = (
                    "local" if rel_posix in local_overlay_relpaths else default_origin
                )
                by_rel[rel_posix] = _stat_companion_asset(
                    candidate,
                    relative_path=rel_posix,
                    containment_root=base_root,
                    origin=origin,
                )

    if overlay_assets_directory is not None:
        with suppress(OSError):
            if not overlay_assets_directory.is_symlink() and overlay_assets_directory.is_dir():
                resolved_overlay = overlay_assets_directory.resolve(strict=True)
                overlay_root = resolved_overlay.parent.parent.resolve()
                for candidate in _iter_tree_paths(resolved_overlay):
                    rel_parts = candidate.relative_to(resolved_overlay).parts
                    if (
                        _is_ignored_asset_parts(rel_parts)
                        or candidate.is_symlink()
                        or not candidate.is_file()
                    ):
                        continue
                    rel_posix = candidate.relative_to(resolved_overlay).as_posix()
                    by_rel[rel_posix] = _stat_companion_asset(
                        candidate,
                        relative_path=rel_posix,
                        containment_root=overlay_root,
                        origin="local",
                    )

    return tuple(by_rel[key] for key in sorted(by_rel))


def _read_indexed_entries(
    root: Path,
    *,
    source: Literal["session", "builtin"],
) -> list[KnowledgeEntry]:
    """Read indexed `KnowledgeEntry` records from `<root>/index.md` tolerating read-only views."""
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
        raw_index = _HTML_COMMENT_RE.sub(
            "", index_path.read_text(encoding="utf-8").lstrip("\ufeff")
        )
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
        vis = resolve_knowledge_tree_visibility(resolved_root, source="builtin")
        pkg_origin = "local" if vis == "private" else "builtin"
        live_sibling_overlay = (
            resolve_sibling_local_overlay_dir(resolved_root) if vis == "public" else None
        )

    current_heading = ""
    entries: list[KnowledgeEntry] = []
    seen: set[str] = set()
    for raw_line in raw_index.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if raw_line.startswith("# ") and not raw_line.startswith("## "):
            continue
        if m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
            if not raw_line.startswith("### "):
                current_heading = m_cat.group(1).strip()
            continue
        m_bul = _INDEX_BULLET_RE.match(raw_line)
        if m_bul is None:
            continue
        indexed_title, rel_posix, raw_summary = m_bul.groups()
        if rel_posix in seen:
            continue
        category, filename = rel_posix.split("/", 1)
        slug = filename.removesuffix(".md")
        target_path = resolved_root / category / filename
        if target_path.is_symlink() or not target_path.is_file():
            continue
        seen.add(rel_posix)
        card_prefix = f"{category}/{slug}/"
        card_overlay_rels = frozenset(
            ov[len(card_prefix) :] for ov in manifest_overlays if ov.startswith(card_prefix)
        )
        overlay_assets_dir: Path | None = None
        if live_sibling_overlay is not None:
            cand_ov = live_sibling_overlay / category / slug
            with suppress(OSError):
                if cand_ov.is_dir() and not cand_ov.is_symlink():
                    overlay_assets_dir = cand_ov.resolve()
        entries.append(
            KnowledgeEntry(
                category=category,
                category_title=current_heading or _humanize_category_slug(category),
                slug=slug,
                title=" ".join(indexed_title.split()),
                summary=" ".join(raw_summary.split()),
                path=target_path,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=_collect_companion_assets(
                    article_path=target_path,
                    source=source,
                    package_origin=pkg_origin,
                    overlay_assets_directory=overlay_assets_dir,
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
            rel_parts = candidate.relative_to(resolved).parts
            if (
                _is_ignored_asset_parts(rel_parts)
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
    """Return sorted descendant paths under `root` without following directory symlinks."""
    found: list[Path] = []
    stack: list[Path] = [root]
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


def _has_unfilled_placeholder(text: str) -> bool:
    """Detect genuine unfilled template stubs while skipping fenced code, inline code, and blockquotes."""
    without_comments = _HTML_COMMENT_RE.sub("", text)
    active_fence: str | None = None
    for raw_line in without_comments.splitlines():
        stripped = raw_line.strip()
        fence_match = _FENCE_RE.match(stripped)
        if fence_match is not None:
            marker = fence_match.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            continue
        if active_fence is not None or not stripped or stripped.startswith(">"):
            continue
        if _ANGLE_PLACEHOLDER_LINE_RE.match(raw_line):
            return True
        line_without_code = _INLINE_CODE_RE.sub(" ", raw_line)
        if _UNFILLED_MARKER_LINE_RE.match(line_without_code):
            return True
    return False
