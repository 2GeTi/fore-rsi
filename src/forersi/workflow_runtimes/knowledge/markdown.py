# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure 9-section Markdown article codec, `index.md` parser, and structural link/citation checks.

Owns the frontmatter-free 9-section knowledge article grammar, the `<root>/index.md` index syntax,
single-source fenced-code-block line iteration, Section-9 citation bounds, relative-link checking,
and public-package machine-local path-leak scanning. Performs no disk mutations and carries zero
dependencies on `subprocess` or `agent_runtimes`.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = [
    "HTML_COMMENT_RE",
    "KNOWLEDGE_SECTIONS_EN",
    "KNOWLEDGE_SECTIONS_ZH",
    "ParsedIndexBullet",
    "ParsedKnowledgeIndex",
    "collect_article_relative_link_errors",
    "collect_markdown_validation_errors",
    "collect_public_companion_file_leak_errors",
    "collect_public_local_path_leak_errors",
    "format_validation_errors",
    "humanize_category_slug",
    "knowledge_template_path",
    "parse_knowledge_index_markdown",
    "parse_knowledge_markdown",
    "validate_category_and_slug",
    "validate_knowledge_markdown",
]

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

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

_SLUG_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_LEADING_HTML_COMMENT_RE = re.compile(r"^\ufeff?(<!--.*?-->)[ \t]*\r?\n", re.DOTALL)
_INDEX_TOP_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$")
_INDEX_CATEGORY_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_INDEX_BULLET_RE = re.compile(
    r"^[-*]\s+\[(.+?)\]\((?:\./)?([a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\.md)\)"
    r"\s*[:：]\s*(.+?)\s*$"
)
_OPEN_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CLOSE_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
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

_MAX_SUMMARY_CHARS = 360


@dataclass(frozen=True, slots=True)
class ParsedIndexBullet:
    """One parsed `- [Title](<category>/<slug>.md): <summary>` bullet inside `index.md`."""

    line_no: int
    category: str
    slug: str
    relative_path: str
    category_title: str
    title: str
    summary: str


@dataclass(frozen=True, slots=True)
class ParsedKnowledgeIndex:
    """Structured result of parsing `<root>/index.md`, shared by readers, rebuilders, and validators."""

    leading_html_comment: str
    top_heading: str | None
    category_titles: dict[str, str]
    bullets: tuple[ParsedIndexBullet, ...]
    errors: tuple[str, ...] = ()


def knowledge_template_path(*, language: Literal["en", "zh"] = "en") -> Path:
    """Return the packaged 9-section Markdown reference template path in `'en'` or `'zh'`.

    Called by `sidecar-knowledge-*` agents and public SDK callers locating the canonical article
    template. Raises `ValueError` for unsupported language codes.
    """
    if language not in ("en", "zh"):
        raise ValueError(f"Invalid template language {language!r}; expected 'en' or 'zh'.")
    suffix = "_zh" if language == "zh" else ""
    return _TEMPLATES_DIR / f"article{suffix}.md"


def parse_knowledge_markdown(
    markdown_text: str,
    *,
    source_label: str = "<markdown>",
) -> tuple[str, str, list[tuple[str, str]]]:
    """Parse `(title, lead_paragraph, [(h2_heading, body), ...])` while rejecting YAML frontmatter.

    Called by `collect_markdown_validation_errors` and `ui.tui.work_progress.graphs.sidecar_parsers`.
    Preserves original line numbers in diagnostics even when a leading HTML SPDX comment is present.
    Raises `ValueError` on empty text, YAML frontmatter, multiple `#` headings, or unclosed fences.
    """
    without_bom = markdown_text.lstrip("\ufeff")
    cleaned = _strip_html_comments_preserving_lines(without_bom)
    stripped_leading = cleaned.lstrip("\r\n ")
    if not stripped_leading:
        raise ValueError(f"{source_label}: knowledge article is empty.")
    if _YAML_FRONTMATTER_RE.match(stripped_leading):
        raise ValueError(
            f"{source_label}: YAML frontmatter (`---`) is not allowed; start directly with "
            "`# <Propositional Title>` followed by a 1-2 sentence opening summary paragraph."
        )

    title: str | None = None
    lead_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    active_fence: str | None = None
    fence_open_line = 0

    for line_no, raw_line in enumerate(cleaned.splitlines(), start=1):
        stripped = raw_line.strip()
        next_fence, toggled = _step_fence_state(active_fence, raw_line)
        if toggled:
            if active_fence is None:
                if title is not None and not sections:
                    raise ValueError(
                        f"{source_label}:{line_no}: opening summary paragraph before the first "
                        "`## ` section must be plain text without fenced code blocks."
                    )
                fence_open_line = line_no
            active_fence = next_fence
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


def parse_knowledge_index_markdown(
    raw_text: str,
    *,
    index_label: str = "index.md",
    strict: bool = False,
) -> ParsedKnowledgeIndex:
    """Parse `<root>/index.md` into its leading comment, heading, categories, and bullets.

    Called by `store._read_indexed_entries` (`strict=False`), `publication.rebuild_knowledge_index`
    (`strict=False`), and `publication.validate_knowledge_tree` (`strict=True`). When `strict=True`,
    malformed lines, missing top/category headings, and duplicate bullets are recorded in `errors`
    instead of silently skipped.
    """
    leading_html_comment = ""
    if m_comment := _LEADING_HTML_COMMENT_RE.match(raw_text):
        leading_html_comment = m_comment.group(1).strip()

    without_comments = _strip_html_comments_preserving_lines(raw_text.lstrip("\ufeff"))
    top_heading: str | None = None
    current_category_title: str | None = None
    category_titles: dict[str, str] = {}
    bullets: list[ParsedIndexBullet] = []
    seen_relpaths: set[str] = set()
    errors: list[str] = []

    for line_no, raw_line in enumerate(without_comments.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if top_heading is None:
            m_top = _INDEX_TOP_HEADING_RE.match(raw_line)
            if m_top is not None and not raw_line.startswith("## "):
                top_heading = m_top.group(1).strip()
                continue
            if strict:
                errors.append(
                    f"{index_label}:{line_no}: start index.md with a top-level `# <Title>` heading."
                )
                continue
        if raw_line.startswith("# ") and not raw_line.startswith("## "):
            if strict:
                errors.append(
                    f"{index_label}:{line_no}: invalid index line {raw_line!r}; expected "
                    "`## <Category>` or `- [Title](<category>/<slug>.md): <summary>`."
                )
            continue
        if m_cat := _INDEX_CATEGORY_HEADING_RE.match(raw_line):
            if raw_line.startswith("### "):
                if strict:
                    errors.append(
                        f"{index_label}:{line_no}: use `## <Category>` headings in index.md."
                    )
                continue
            current_category_title = m_cat.group(1).strip()
            continue
        m_bul = _INDEX_BULLET_RE.match(raw_line)
        if m_bul is None:
            if strict:
                errors.append(
                    f"{index_label}:{line_no}: invalid index line {raw_line!r}; expected "
                    "`## <Category>` or `- [Title](<category>/<slug>.md): <summary>`."
                )
            continue
        if not current_category_title and strict:
            errors.append(
                f"{index_label}:{line_no}: place bullet `{raw_line}` under a `## <Category>` heading."
            )
            continue
        indexed_title, rel_posix, raw_summary = m_bul.groups()
        if rel_posix in seen_relpaths:
            if strict:
                errors.append(f"{index_label}:{line_no}: duplicate index entry {rel_posix!r}.")
            continue
        seen_relpaths.add(rel_posix)
        category, filename = rel_posix.split("/", 1)
        slug = filename.removesuffix(".md")
        if current_category_title:
            category_titles.setdefault(category, current_category_title)
        bullets.append(
            ParsedIndexBullet(
                line_no=line_no,
                category=category,
                slug=slug,
                relative_path=rel_posix,
                category_title=current_category_title or humanize_category_slug(category),
                title=" ".join(indexed_title.split()),
                summary=" ".join(raw_summary.split()),
            )
        )

    return ParsedKnowledgeIndex(
        leading_html_comment=leading_html_comment,
        top_heading=top_heading,
        category_titles=category_titles,
        bullets=tuple(bullets),
        errors=tuple(errors),
    )


def collect_markdown_validation_errors(
    markdown_text: str,
    *,
    source_label: str = "<markdown>",
) -> tuple[str | None, str, list[str]]:
    """Validate structural 9-section invariants and return `(title, lead_summary, errors)`.

    Called by `validate_knowledge_markdown`, `publication.rebuild_knowledge_index`, and
    `publication.validate_knowledge_tree` to aggregate all structural errors in one pass.
    """
    try:
        title, lead, sections = parse_knowledge_markdown(markdown_text, source_label=source_label)
    except ValueError as err:
        return None, "", [str(err)]

    errors: list[str] = []
    if _has_unfilled_placeholder(title):
        errors.append(f"{source_label}: replace placeholder in `# <Title>` with a real title.")

    lead_summary = _extract_lead_summary(lead)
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


def format_validation_errors(
    errors: Sequence[str],
    *,
    scope_label: str,
) -> str:
    """Format one or more collected structural validation errors into a single deduplicated message."""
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

    Called by public SDK consumers and `workflows.task.default.reference_adoption`. Enforces:
        1. Zero YAML frontmatter, single `# <Propositional Title>`, and a non-empty opening summary
           before the first `## ` heading.
        2. Exact 9 ordered `## ` sections (uniformly English or Simplified Chinese), all non-empty
           with no unfilled template stubs outside code blocks or blockquotes.
        3. Numbered `- [1] ...` Section-9 references and in-range inline `[k]` prose citations.
    Raises `ValueError` aggregating all violations found in the article.
    """
    title, lead_summary, errors = collect_markdown_validation_errors(
        markdown_text,
        source_label=source_label,
    )
    if errors or title is None:
        raise ValueError(format_validation_errors(errors, scope_label=source_label))
    return title, lead_summary


def validate_category_and_slug(category: str, slug: str, *, root: Path) -> None:
    """Validate lowercase kebab-case `<category>/<slug>.md` naming under `root`."""
    if slug == "index" or slug.endswith("_zh"):
        raise ValueError(
            f"Reserved entry filename `{category}/{slug}.md` under {root}; write a topic slug."
        )
    if not _SLUG_SEGMENT_RE.match(category) or not _SLUG_SEGMENT_RE.match(slug):
        raise ValueError(
            "Use lowercase kebab-case ASCII directory and file names (`<category>/<slug>.md`, "
            f"letters/digits/hyphens only); got `{category}/{slug}.md` under {root}."
        )


def humanize_category_slug(category: str) -> str:
    """Convert a kebab/snake-case category directory name into a default display heading."""
    return category.replace("-", " ").replace("_", " ").strip().capitalize() or "General"


def collect_article_relative_link_errors(
    article_path: Path,
    markdown_text: str,
    *,
    resolved_root: Path,
    shadowed_cards: frozenset[str] = frozenset(),
) -> list[str]:
    """Return errors for any broken or escaping `../<category>/<slug>.md` or `./<slug>/...` link.

    Called by `publication.validate_knowledge_tree` across every article in a knowledge tree.
    Links targeting cards (or categories) already pruned from a mounted snapshot and recorded in
    `shadowed_cards` remain valid because the overriding card now lives in `<session>/knowledge/`.
    """
    without_comments = _strip_html_comments_preserving_lines(markdown_text.lstrip("\ufeff"))
    article_dir = article_path.parent.resolve(strict=True)
    shadowed_categories = {card.split("/", 1)[0] for card in shadowed_cards if "/" in card}
    errors: list[str] = []

    for line_no, raw_line in _iter_unfenced_lines(without_comments):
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


def collect_public_local_path_leak_errors(file_path: Path, text: str) -> list[str]:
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


def collect_public_companion_file_leak_errors(asset_path: Path) -> list[str]:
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
    return collect_public_local_path_leak_errors(asset_path, decoded)


# ------------------------------------------------------------------
# Private fence, placeholder, summary, and Section-9 citation helpers
# ------------------------------------------------------------------


def _strip_html_comments_preserving_lines(text: str) -> str:
    """Remove HTML comments while preserving newline counts so reported line numbers stay exact."""
    return HTML_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _step_fence_state(active_fence: str | None, raw_line: str) -> tuple[str | None, bool]:
    """Advance CommonMark 4.5 fenced-code-block state on `raw_line`, returning `(next_fence, toggled)`.

    Enforces 0-3 leading spaces for opening and closing fences, forbids backticks inside a backtick
    opening fence's info string (so leading inline `` ```code``` `` never opens a fence), and
    requires closing fences to match the opening character at equal or greater length with only
    trailing spaces or tabs.
    """
    if active_fence is None:
        open_match = _OPEN_FENCE_RE.match(raw_line)
        if open_match is None:
            return None, False
        marker, info = open_match.groups()
        if marker[0] == "`" and "`" in info:
            return None, False
        return marker, True

    close_match = _CLOSE_FENCE_RE.match(raw_line)
    if close_match is None:
        return active_fence, False
    marker = close_match.group(1)
    if marker[0] == active_fence[0] and len(marker) >= len(active_fence):
        return None, True
    return active_fence, False


def _iter_unfenced_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield 1-based `(line_no, raw_line)` for non-blank lines outside fenced code blocks."""
    active_fence: str | None = None
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        active_fence, toggled = _step_fence_state(active_fence, raw_line)
        if toggled or active_fence is not None or not raw_line.strip():
            continue
        yield line_no, raw_line


def _extract_lead_summary(lead_paragraph: str) -> str:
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


def _has_unfilled_placeholder(text: str) -> bool:
    """Detect genuine unfilled template stubs while skipping fenced code, inline code, and blockquotes."""
    without_comments = _strip_html_comments_preserving_lines(text)
    for _, raw_line in _iter_unfenced_lines(without_comments):
        if raw_line.lstrip().startswith(">"):
            continue
        if _ANGLE_PLACEHOLDER_LINE_RE.match(raw_line):
            return True
        line_without_code = _INLINE_CODE_RE.sub(" ", raw_line)
        if _UNFILLED_MARKER_LINE_RE.match(line_without_code):
            return True
    return False


def _collect_references_section_errors(
    body: str,
    *,
    heading: str,
    source_label: str,
) -> tuple[int, list[str]]:
    """Verify `## References` / `## 参考资料` uses `- [1] ...` items and clickable `https://` links."""
    without_comments = _strip_html_comments_preserving_lines(body)
    numbered_indices: list[int] = []
    errors: list[str] = []

    for _, raw_line in _iter_unfenced_lines(without_comments):
        stripped = raw_line.strip()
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
    without_comments = _strip_html_comments_preserving_lines(body_before_refs.lstrip("\ufeff"))
    without_display_math = _DISPLAY_MATH_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        without_comments,
    )
    valid_inline_citations = 0
    errors: list[str] = []

    for line_no, raw_line in _iter_unfenced_lines(without_display_math):
        stripped = raw_line.strip()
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
